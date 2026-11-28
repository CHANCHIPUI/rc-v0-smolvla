# Reality Check policy: v0 pipeline check

A contract v0 / schema v3 class policy for the AI Engine Reality Check hackathon. It wraps LeRobot
SmolVLA (`lerobot==0.7.0`, in the judged image) and exists to exercise the submission pipeline:
loading from `/weights`, warmup, `/act` latency and memory. The checkpoint is not trained for this
cell, so this version is not expected to score.

- Entry point: `policy.smolvla:SmolVLAPolicy` (`manifest.json`)
- Weights: a public, ungated Hugging Face model repo mounted at `/weights`; its model card lists the
  sources and licences. The SmolVLM2 backbone ships inside it as an offline hub cache (`hub-cache/`),
  and the policy points `HF_HUB_CACHE` there before importing LeRobot.
- Inputs used: `images.{wrist,left,right}` (camera1..3), `proprio.joint_pos`, `instruction`.
  `goal` is ignored.
- Output: one `joint_delta` per call, each value clipped to ±0.05 rad; gripper held open.

## Self-test

```sh
python3 scripts/selftest.py --weights /path/to/snapshot   # must end with ALL PASS
```

Built from the official starter (`rc_sdk/`, `scripts/`, `examples/` are the starter's, unchanged),
with the SmolVLA adapter adapted from `lucasucal/rc-mock-smolvla`.
