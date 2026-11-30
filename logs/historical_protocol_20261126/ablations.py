"""Single-change experiments for the archived training protocols."""
from copy import deepcopy
import inspect
from textwrap import dedent

MIRROR_PROBABILITY = {"mirror_labeled": 0.50, "mirror025": 0.25}
PSEUDO_WEIGHT = {"pseudo005": 0.05, "pseudo020": 0.20}
TEMPORAL_STUDENT = "temporal_student"


class MirrorITOP:
    """Reflect a centered window and preserve anatomical joint identities."""

    def __init__(self):
        from misc.skeleton import ITOPSkeleton

        self.permutation = ITOPSkeleton.flip_indices

    def __call__(self, sample):
        mirrored = []
        for cloud in sample["point_clouds"]:
            points = cloud.copy()
            points[..., 0] *= -1
            mirrored.append(points)
        sample["point_clouds"] = mirrored
        pose = sample["keypoints"][..., self.permutation, :].copy()
        pose[..., 0] *= -1
        sample["keypoints"] = pose
        return sample


def use_student_temporal_predictions(smoke):
    from model import model_api

    original = model_api.LitModel._calculate_loss
    source = dedent(inspect.getsource(original))
    archived_call = "unsup_loss(x_unsup, y_unsup_t0_pseudo, y_unsup_t1_pseudo)"
    student_call = "unsup_loss(x_unsup, y_unsup_t0_hat, y_unsup_t1_hat)"
    assert source.count(archived_call) == 1
    namespace = {}
    exec(compile(source.replace(archived_call, student_call), inspect.getfile(original), "exec"),
         vars(model_api), namespace)
    calculate_loss = namespace["_calculate_loss"]

    if not smoke:
        model_api.LitModel._calculate_loss = calculate_loss
        return

    def check_temporal_gradient(self, batch):
        losses, x, y, prediction = calculate_loss(self, batch)
        torch = model_api.torch
        for name, value in losses.items():
            assert torch.isfinite(value).item(), f"{name} is not finite"
        temporal = (self.hparams.w_dynamic * losses["loss_unsup_dynamic"] +
                    self.hparams.w_static * losses["loss_unsup_static"])
        student = tuple(self.model.parameters())
        teacher = tuple(self.model_teacher.parameters())
        gradients = torch.autograd.grad(temporal, student + teacher, allow_unused=True,
                                        retain_graph=True)
        student_gradients = [grad.float().norm() for grad in gradients[:len(student)]
                             if grad is not None]
        norm = torch.stack(student_gradients).norm().item()
        assert 0 < norm < float("inf")
        assert all(grad is None for grad in gradients[len(student):])
        print(f"Temporal gradient on the real batch: student={norm:.8g}, teacher=0; "
              f"dynamic={losses['loss_unsup_dynamic'].item():.8g}, "
              f"static={losses['loss_unsup_static'].item():.8g}", flush=True)
        return losses, x, y, prediction

    model_api.LitModel._calculate_loss = check_temporal_gradient


def apply_training_ablation(config, name, *, smoke=False):
    if name in PSEUDO_WEIGHT:
        assert config["w_pseudo"] == 0.1
        config["w_pseudo"] = PSEUDO_WEIGHT[name]
        return
    if name == TEMPORAL_STUDENT:
        assert config["w_pseudo"] == 0.10
        assert config["w_static"] == config["w_dynamic"] == 0.01
        use_student_temporal_predictions(smoke)
        return

    probability = MIRROR_PROBABILITY[name]
    from dataset import transforms

    transforms.MirrorITOP = MirrorITOP
    # The archive aliases this transform list to test_pipeline.
    pipeline = deepcopy(config["ref_pipeline"])
    operations = [stage["name"] for stage in pipeline]
    assert operations.index("ToITOP") < operations.index("Normalize") < operations.index("Pad")
    pipeline.insert(operations.index("Pad"), {"name": "MirrorITOP", "params": None, "prob": probability})
    config["ref_pipeline"] = pipeline
