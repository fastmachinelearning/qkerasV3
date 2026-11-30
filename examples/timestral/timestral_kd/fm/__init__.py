"""Tiny forecasting foundation model with the architecture of a distilled GateMate student.

Modules
    synth      synthetic pre-training series (KernelSynth-style GPs, trend/season, ARMA, regimes, spikes, process)
    corpus     real-world pre-training corpus + held-out zero-shot sets (autogluon/chronos_datasets)
    pretrain   pre-training from scratch (pinball loss on ground truth), float and QAT stages
    zeroshot   zero-shot evaluation protocol (seasonal naive, Timestral-5M, students, GateMate engine)
"""
