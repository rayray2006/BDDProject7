"""nnU-Net trainers that skip nnU-Net's own end-of-training validation.

With fold "all" nnU-Net's validation set is the training set, so the prediction it runs after the
last epoch scores the model on cases it was trained on. It is meaningless for our experiments, and on
the 1024 x 1024 SegRap scans with 45 organs it takes several GPU minutes per case and runs out of
memory (job 55844359). src/evaluate.py predicts the held-out test cases instead.

The NoMirroring trainers also turn off nnU-Net's mirroring, in training augmentation and in test-time
augmentation. Mirroring moves left organs to the right without renaming their labels, so with SegRap's
22 left/right pairs it teaches the model that X_L and X_R look the same (dataset 110 put them on the
wrong side; see src/lr_check.py). Without test-time mirroring, prediction also runs one pass per patch
instead of eight.

nnU-Net finds these classes through the nnUNet_extTrainer environment variable, which src/config.py
points at this folder, so the installed nnunetv2 package is not modified.
"""
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import (
    nnUNetTrainer_1epoch, nnUNetTrainer_5epochs, nnUNetTrainer_250epochs)


class _SkipValidation:
    def perform_actual_validation(self, save_probabilities: bool = False):
        self.print_to_log_file("Skipping nnU-Net's own validation (fold 'all' would validate on the training "
                               "cases); src/evaluate.py scores the test cases.")


class _NoMirroring:
    """As nnU-Net's nnUNetTrainerNoMirroring: no mirroring in training, and none at test time (the
    checkpoint stores inference_allowed_mirroring_axes = None, which the predictor then uses)."""
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, _ = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, None


class nnUNetTrainerNoVal(_SkipValidation, nnUNetTrainer):
    """1000 epochs, as nnUNetTrainer."""


class nnUNetTrainerNoVal_1epoch(_SkipValidation, nnUNetTrainer_1epoch):
    pass


class nnUNetTrainerNoVal_5epochs(_SkipValidation, nnUNetTrainer_5epochs):
    pass


class nnUNetTrainerNoVal_250epochs(_SkipValidation, nnUNetTrainer_250epochs):
    pass


class nnUNetTrainerNoVal_NoMirroring_1epoch(_SkipValidation, _NoMirroring, nnUNetTrainer_1epoch):
    """Smoke test of the NoMirroring setup."""


class nnUNetTrainerNoVal_NoMirroring_250epochs(_SkipValidation, _NoMirroring, nnUNetTrainer_250epochs):
    pass
