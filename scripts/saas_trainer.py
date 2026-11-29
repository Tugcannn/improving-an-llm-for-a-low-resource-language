"""SAAS: Saturation-Aware Alignment Scheduling, as an opt-in layer over MidAlign.

MidAlign's `AlternateTrainer` is left completely untouched: everything here lives in a
subclass that is only instantiated when `--use_saas` is passed. With the flag off, nothing
in this file runs and training is bit-for-bit MidAlign.

Two pieces:

1. `DualAdamW` -- two independent AdamW states over the *same* LoRA parameters. The LM
   objective steps one, the contrastive objective steps the other, so neither objective's
   gradient noise pollutes the other's second-moment estimate. It subclasses
   `torch.optim.Optimizer`, so accelerate wraps and drives it exactly like the single
   optimizer MidAlign uses, and its `param_groups` alias the LM optimizer's -- which keeps
   the existing HF LR scheduler driving `lr_lm` and nothing else.

2. `SaasTrainer` -- on every contrastive step, reads in-batch top-1 retrieval accuracy off
   the [B, B] cosine matrix the model already computed, smooths it, and sets

       lr_align = lr_min + (lr_max - lr_min) * (1 - acc_ema)

   so alignment backs off as it succeeds instead of grinding on a solved objective.

Prerequisite (enforced, not assumed): `gradient_accumulation_steps == 1`.

MidAlign flips the task flag once per micro-batch while the optimizer steps once per
accumulation window, so with the usual `gradient_accumulation_steps=4` a single
`optimizer.step()` consumes 2 LM micro-batches and 2 contrastive ones, summed into one
`.grad` buffer. Two optimizers cannot separate contributions that are already added
together, so "LM step" and "contrastive step" only denote real optimizer steps when the
accumulation window is one micro-batch long. `SaasTrainer.__init__` raises otherwise
rather than silently applying the wrong optimizer to half the gradients.
"""

from typing import Any, Dict, List, Optional, Union

import torch
import torch.distributed as dist
from torch import nn

from transformers import AlternateTrainer
from transformers.utils import logging

logger = logging.get_logger(__name__)


class DualAdamW(torch.optim.Optimizer):
    """Two AdamW states over the same parameters; `step()` applies the active one.

    `param_groups` is aliased to the LM optimizer's list, so an HF LR scheduler attached to
    this object writes straight into `lr_lm` and never touches `lr_align`.
    """

    def __init__(self, param_groups: List[Dict[str, Any]], lr_lm: float, lr_align: float, **adam_kwargs):
        # `dict(g)` copies the group metadata but keeps the same `params` list objects, so
        # both optimizers own the identical parameters -- which is the point.
        lm_groups = [dict(g) for g in param_groups]
        align_groups = [dict(g, weight_decay=0.0) for g in param_groups]

        self._lm = torch.optim.AdamW(lm_groups, lr=lr_lm, **adam_kwargs)
        self._align = torch.optim.AdamW(align_groups, lr=lr_align, **adam_kwargs)

        super().__init__([dict(g) for g in param_groups], dict(lr=lr_lm, **adam_kwargs))
        # Alias AFTER super().__init__, which builds its own list.
        self.param_groups = self._lm.param_groups

        self.active = "lm"
        # True once any micro-batch in the current accumulation window produced a non-zero
        # alignment gradient. Reset only when an alignment step is taken or skipped, so a
        # window spanning several micro-batches is judged as a whole.
        self._align_window_active = False
        self.skipped_align_steps = 0

    def note_align_batch(self, active: bool) -> None:
        self._align_window_active = self._align_window_active or bool(active)

    def _window_active_all_ranks(self) -> bool:
        """Every rank must reach the same skip decision, or they desynchronise."""
        local = self._align_window_active
        if dist.is_available() and dist.is_initialized():
            device = self._align.param_groups[0]["params"][0].device
            flag = torch.tensor([1.0 if local else 0.0], device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            return bool(flag.item() > 0.0)
        return local

    def step(self, closure=None):
        if self.active == "align":
            take_step = self._window_active_all_ranks()
            self._align_window_active = False
            if not take_step:
                # Every pair in this window already cleared the margin, so the alignment
                # gradient is exactly zero. Calling step() anyway would still move the
                # parameters, because Adam's momentum carries the previous direction --
                # and it would advance the optimizer's own step counter, changing the bias
                # correction for later updates. So take no step at all.
                self.skipped_align_steps += 1
                return None
            return self._align.step(closure)
        return self._lm.step(closure)

    def zero_grad(self, set_to_none: bool = True):
        # Both, per spec -- the shared parameters mean either call would suffice, but being
        # explicit keeps this correct if the two ever stop sharing.
        self._lm.zero_grad(set_to_none=set_to_none)
        self._align.zero_grad(set_to_none=set_to_none)

    def set_align_lr(self, lr: float) -> None:
        for g in self._align.param_groups:
            g["lr"] = lr

    def get_align_lr(self) -> float:
        return float(self._align.param_groups[0]["lr"])

    # Checkpoints must carry both states; the default implementation would only see the
    # aliased LM groups plus this object's own (empty) `state`.
    def state_dict(self):
        return {"lm": self._lm.state_dict(), "align": self._align.state_dict()}

    def load_state_dict(self, state_dict):
        self._lm.load_state_dict(state_dict["lm"])
        self._align.load_state_dict(state_dict["align"])
        self.param_groups = self._lm.param_groups


class SaasTrainer(AlternateTrainer):
    """`AlternateTrainer` plus per-objective optimizers and an accuracy-driven lr_align."""

    def __init__(
        self,
        *args,
        lr_align_max: Optional[float] = None,
        lr_align_min: Optional[float] = None,
        saas_margin: float = 0.1,
        saas_acc_ema: float = 0.9,
        kl_beta: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if self.args.gradient_accumulation_steps != 1:
            raise ValueError(
                "--use_saas requires --gradient_accumulation_steps 1. MidAlign flips the "
                "task flag per micro-batch, so with accumulation > 1 one optimizer step "
                f"mixes both objectives in a single .grad buffer (got "
                f"{self.args.gradient_accumulation_steps}); two optimizers cannot separate "
                "gradients that are already summed. Raise --per_device_train_batch_size if "
                "you need the effective batch back."
            )

        base_lr = float(self.args.learning_rate)
        self.lr_align_max = base_lr if lr_align_max is None else float(lr_align_max)
        self.lr_align_min = 0.1 * base_lr if lr_align_min is None else float(lr_align_min)
        if self.lr_align_min > self.lr_align_max:
            raise ValueError(
                f"lr_align_min ({self.lr_align_min}) must not exceed lr_align_max ({self.lr_align_max})"
            )
        self.saas_margin = float(saas_margin)
        self.saas_acc_ema = float(saas_acc_ema)
        self.kl_beta = float(kl_beta)
        self._peft_ref: Optional[nn.Module] = None
        self._last_kl: Optional[float] = None

        self._dual_opt: Optional[DualAdamW] = None
        self._cosine_module: Optional[nn.Module] = None
        self._acc_ema: Optional[float] = None
        self._last_batch_acc: Optional[float] = None
        self._last_lr_align: float = self.lr_align_max

        logger.info(
            f"SaasTrainer: lr_lm={base_lr} lr_align in [{self.lr_align_min}, {self.lr_align_max}] "
            f"margin={self.saas_margin} acc_ema={self.saas_acc_ema}"
        )

    # ------------------------------------------------------------------ optimizers

    def create_optimizer(self):
        """Build `DualAdamW` from the param groups HF would have used anyway.

        Delegating to `super().create_optimizer()` first means the decay/no-decay split and
        every `TrainingArguments` knob are honoured exactly as in a normal run; only the
        optimizer object wrapping those groups changes.
        """
        if self.optimizer is not None:
            return self.optimizer

        super().create_optimizer()
        std = self.optimizer
        if not isinstance(std, torch.optim.AdamW):
            raise ValueError(
                f"--use_saas expects an AdamW optimizer (got {type(std).__name__}); "
                "pass --optim adamw_torch or drop --use_saas."
            )

        groups = [{"params": g["params"], "weight_decay": g["weight_decay"]} for g in std.param_groups]
        adam_kwargs = {"betas": std.defaults["betas"], "eps": std.defaults["eps"]}

        self._dual_opt = DualAdamW(
            groups,
            lr_lm=float(self.args.learning_rate),
            lr_align=self.lr_align_max,
            **adam_kwargs,
        )
        self.optimizer = self._dual_opt
        n_params = sum(len(g["params"]) for g in groups)
        logger.info(
            f"SaasTrainer: two AdamW states over {n_params} parameter tensors "
            f"(opt_align uses weight_decay=0)"
        )
        return self.optimizer

    # ------------------------------------------------------------------ SAAS schedule

    def _find_cosine_module(self, model: nn.Module) -> Optional[nn.Module]:
        """Locate the module that publishes `_last_contrastive_cosine`.

        Attribute *reads* pass through PEFT/accelerate wrappers but the attribute is set on
        the inner causal-LM, so search the submodule tree once and cache it.
        """
        if self._cosine_module is not None:
            return self._cosine_module
        for m in model.modules():
            if "_last_contrastive_cosine" in vars(m):
                self._cosine_module = m
                return m
        return None

    def _batch_top1_accuracy(self, cosine: torch.Tensor) -> float:
        """Mean of both directions' top-1 accuracy, requiring a `margin` over the best negative."""
        cos = cosine.detach().float()
        diag = cos.diagonal()
        off = cos.clone()
        off.fill_diagonal_(float("-inf"))
        row_ok = diag >= off.max(dim=1).values + self.saas_margin
        col_ok = diag >= off.max(dim=0).values + self.saas_margin
        return 0.5 * (row_ok.float().mean().item() + col_ok.float().mean().item())

    def _update_align_lr(self, model: nn.Module) -> None:
        mod = self._find_cosine_module(model)
        if mod is None:
            return
        cosine = getattr(mod, "_last_contrastive_cosine", None)
        if cosine is None or cosine.ndim != 2 or cosine.shape[0] != cosine.shape[1] or cosine.shape[0] < 2:
            return

        acc = self._batch_top1_accuracy(cosine)
        if self._acc_ema is None:
            self._acc_ema = acc
        else:
            a = self.saas_acc_ema
            self._acc_ema = a * self._acc_ema + (1.0 - a) * acc

        # Unchanged by the margin objective, and safe when the alignment loss is exactly
        # zero: the controller is driven by in-batch accuracy, never by the loss value, and
        # the expression below contains no division or log. acc_ema = 1 simply pins
        # lr_align at lr_align_min -- and such a window is skipped outright anyway.
        lr_align = self.lr_align_min + (self.lr_align_max - self.lr_align_min) * (1.0 - self._acc_ema)
        self._dual_opt.set_align_lr(lr_align)

        self._last_batch_acc = acc
        self._last_lr_align = lr_align
        # Consume it, so a stale matrix can never be read on a later step.
        mod._last_contrastive_cosine = None

    # ------------------------------------------------------------------ retention KL

    def _peft_model(self, model: nn.Module) -> Optional[nn.Module]:
        """The PEFT wrapper, whose `disable_adapter()` turns the student back into the
        frozen pre-training model. Using it as the teacher costs no extra memory and is
        exactly the model we started from -- no second copy to load or keep in sync."""
        if self._peft_ref is not None:
            return self._peft_ref
        m = model
        while not hasattr(m, "disable_adapter") and hasattr(m, "module"):
            m = m.module
        if hasattr(m, "disable_adapter"):
            self._peft_ref = m
            return m
        return None

    def _retention_kl(self, model: nn.Module, inputs: Dict[str, Any],
                      student_logits: torch.Tensor) -> Optional[torch.Tensor]:
        """Per-token KL( p_base || p_theta ), averaged over non-padding target positions.

        Positions are the ones the cross-entropy already scores (`labels != -100`), shifted
        the same way, so the two terms are defined on identical tokens.
        """
        peft = self._peft_model(model)
        labels = inputs.get("labels")
        if peft is None or labels is None:
            return None

        # eval() so the teacher is deterministic. Qwen2.5 has attention_dropout=0.0, so this
        # changes nothing today -- it is here so a model that does use dropout cannot turn
        # the KL target into a different distribution on every step without anyone noticing.
        #
        # But eval() also flips the model's own metric reporting into its "eval" branch, so
        # the teacher would log its loss on TRAINING batches as `eval_task_loss` and pollute
        # the evaluation metrics. Detach the reporter for the duration of the teacher pass.
        # Replaced with a no-op rather than deleted: `report_metrics` also exists on the
        # class (MultiTaskModuleMixin), so deleting the instance attribute would fall back
        # to the class method, whose signature needs the `state` the trainer binds in.
        was_training = model.training
        reporters = [m for m in model.modules() if "report_metrics" in vars(m)]
        saved = [m.report_metrics for m in reporters]
        model.eval()
        for m in reporters:
            m.report_metrics = lambda **kw: None
        try:
            with torch.no_grad():
                with peft.disable_adapter():
                    teacher_logits = model(**inputs, output_hidden_states=True).logits.float()
        finally:
            for m, fn in zip(reporters, saved):
                m.report_metrics = fn
            if was_training:
                model.train()

        # Same shift as the LM cross-entropy: position t predicts token t+1.
        s_logits = student_logits[..., :-1, :]
        t_logits = teacher_logits[..., :-1, :]
        tgt = labels[..., 1:]
        mask = (tgt != -100)
        if mask.sum() == 0:
            return None

        s_sel = s_logits[mask]                      # [n_valid, vocab]
        t_sel = t_logits[mask]
        del teacher_logits, t_logits, s_logits

        s_logp = torch.log_softmax(s_sel.float(), dim=-1)
        t_logp = torch.log_softmax(t_sel, dim=-1)
        # KL(target || input) with log_target=True, summed over the vocabulary and then
        # averaged over tokens -- so beta is comparable across batches of different length.
        kl = torch.nn.functional.kl_div(s_logp, t_logp, log_target=True, reduction="none").sum(-1)
        return kl.mean()

    def compute_loss(self, model, inputs, return_outputs=False):
        """`L_LM = L_CE + beta * L_keep`, applied to LM steps only.

        The alignment step is untouched, which keeps the KL term separable from everything
        SAAS and the margin objective do. Off when `kl_beta == 0`, and never applied during
        evaluation so `eval_loss` stays comparable with runs that do not use it.
        """
        want_kl = (self.kl_beta > 0.0 and self.train_task_data_flag and model.training)
        if not want_kl:
            return super().compute_loss(model, inputs, return_outputs)

        loss, outputs = super().compute_loss(model, inputs, return_outputs=True)
        kl = self._retention_kl(model, inputs, outputs.logits)
        if kl is not None:
            self._last_kl = float(kl.detach().item())
            loss = loss + self.kl_beta * kl
        return (loss, outputs) if return_outputs else loss

    # ------------------------------------------------------------------ hooks

    def training_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        skip_backward: bool = False,
    ) -> torch.Tensor:
        # `train_task_data_flag` was flipped by the training loop just before this call:
        # True -> LM-only step, False -> contrastive-only step.
        is_lm_step = self.train_task_data_flag
        self._dual_opt.active = "lm" if is_lm_step else "align"

        loss = super().training_step(model, inputs, skip_backward=skip_backward)

        if not is_lm_step:
            # Set lr_align from THIS batch's accuracy before the loop steps opt_align.
            self._update_align_lr(model)
            # Margin objective only: record whether this micro-batch contributed any
            # gradient, so a fully-satisfied accumulation window can skip its step.
            mod = self._find_cosine_module(model)
            if mod is not None:
                self._dual_opt.note_align_batch(getattr(mod, "_last_alignment_active", True))
        return loss

    def log(self, logs: Dict[str, float]) -> None:
        if self._acc_ema is not None:
            logs = dict(logs)
            logs["batch_acc"] = round(float(self._last_batch_acc), 4)
            logs["acc_ema"] = round(float(self._acc_ema), 4)
            # The learning rate opt_align will actually use, not the nominal lr_lm.
            logs["lr_align"] = float(self._last_lr_align)
            logs["align_skipped"] = int(self._dual_opt.skipped_align_steps)
        if self._last_kl is not None:
            logs = dict(logs)
            logs["keep_kl"] = round(float(self._last_kl), 5)
        super().log(logs)
