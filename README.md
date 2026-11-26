# Hypophora

*The new series of "Can AI...?"*

A hypophora is a question you ask, then answer yourself. Every episode of this series is one.

Each episode starts from a real moment where people faced a situation with no good options: some found a way through, and some didn't. We rebuild that moment as faithfully as we can, hand the controls to an AI that has never seen it, and ask one question: **can it do what they did?**

The answer isn't always yes, and that's the point.

---

## How it works

Every episode follows the same loop:

1. **Research.** Reconstruct what happened from public records: the timeline, the conditions, and the constraints the people involved were working under.
2. **Simulate.** Build an environment that reproduces those conditions closely enough to make the comparison meaningful.
3. **Train.** Let the AI learn the task from scratch through trial and error, with no recordings of the right answer to copy.
4. **Compare fairly.** People don't react instantly or see perfect information. Each scenario is run with and without human-like limits, so the AI's result can be read against what was actually possible.
5. **Show it.** Turn the AI's attempts into footage, side by side with what really happened.

Behind the scenes, AI agents handle research, design and planning. Plain, deterministic code handles training, monitoring and rendering. A human signs off at every stage that costs money, compute or credibility.

---

## Repository layout

| Folder | What it holds |
|---|---|
| `orchestrator/` | The agent pipeline that moves an episode from research to finished footage |
| `scenario/` | The reconstructed facts and starting conditions for each episode |
| `simulator/` | Vehicle and environment models |
| `rl_utils/` | Training environments, objectives and training scripts |
| `replay/` | Turns training results into replay files and rendered footage |
| `video_editor/` | Assets and render plans for each episode |
| `tools/` | Analysis scripts and a live training dashboard |

Training outputs, rendered media, large assets and credentials are kept out of the repository.

---

## Status

Episode 1 is in production. Episodes are announced when they're released.

## License

Code is released under the [Apache License 2.0](LICENSE). Third-party assets keep their own licenses; see the `license.txt` file next to each one.
