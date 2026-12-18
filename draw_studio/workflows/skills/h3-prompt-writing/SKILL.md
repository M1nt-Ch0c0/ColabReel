---
name: h3-prompt-writing
description: Write MiniMax H3 video generation prompts for T2VA, I2VA, FL2VA, L2VA, and Ref2VA. Use when rewriting multimodal requests into H3 prompt structures, composing integrated_multimodal_description, overall_soundscape, and non_diegetic_music, aligning keyframes, or defining reference labels for images, videos, and audio.
---

# H3 Prompt Writing

## Workflow

1. Identify the input mode: T2VA, I2VA, FL2VA, L2VA, or full-reference Ref2VA.
2. When rewriting inside ColabReel, call `studio_rewrite_prompt` first to load the authoritative mode guide, current shot materials, and reference images.
3. For base text/keyframe modes (T2VA / I2VA / FL2VA / L2VA), follow the exact three-section structure:
   - `integrated_multimodal_description`
   - `overall_soundscape`
   - `non_diegetic_music`
4. For full-reference mode (Ref2VA), follow the exact six-section structure:
   - `subject_definitions`
   - `summary`
   - `retention_analysis`
   - `detailed_description`
   - `overall_soundscape`
   - `non_diegetic_music`
5. Preserve exact field names, section order, reference labels, and timing notation.

## Verbatim Alignment Headers (Keyframe Modes)

- **T2VA**: No alignment header; start directly with `integrated_multimodal_description: [Shot 1] ...`.
- **I2VA** (first frame only):
  `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`
- **FL2VA** (first + last frames):
  `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.`
- **L2VA** (last frame only):
  `How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the S.SS-second mark of the target video.`
- Follow the alignment header with one blank line before `integrated_multimodal_description:`. Never translate the alignment header into Chinese.

## Frame Length & Timing Rules

- MiniMax-H3 runs at a fixed **24 fps** and requires `num_frames` strictly aligned to **`17*n + 5`** in the range **`124–345` frames** (5.2–14.4 seconds).
- Standard presets: `124` (5.17s), `175` (7.29s), `243` (10.12s), `345` (14.38s).
- Every shot cut timestamp (`[Shot 2] At 00:03.500, the camera cuts to...`) must be strictly increasing and stay within the requested duration.

## Reference Labels & Output Rules

- Write all sections in English; preserve original language only inside `<d>[Language] ...</d>` dialogue/lyrics and quoted on-screen text.
- Keep reference labels (`<Subject N>`, `<Picture N>`, `<Video N>`, `<Audio N>`) consistent across every section in Ref2VA.
- Describe camera motion naturally as action + amplitude + speed (e.g. `pushes in with small amplitude at slow speed`).
- Describe concrete visuals, lighting, actions, and synchronized sound rather than abstract adjectives.
- Consistency asymmetry: video generation holds character likeness well, but tends to drift on background/environment after 2–3 seconds. Anchor key light direction/temperature, fixed background objects, and spatial layout explicitly; for multi-segment continuations, prefer native `ref2va` (`video_task: "continue"` with `video_from`/`video_round_id`) or `auto_chain` last-frame continuation paired with per-node `scene_index`.
