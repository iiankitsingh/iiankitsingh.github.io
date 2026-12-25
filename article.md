# An aspect ratio is not a resolution: lessons from FFmpeg Skill 5.0

*How a small video-sizing bug exposed a broader engineering problem: defining the output contract before writing the implementation.*

A video automation tool can return a valid MP4, report success and still deliver the wrong product. Consider a landscape recording at 1280 × 720 pixels. You request a vertical version for a mobile-first channel. The tool writes a 406 × 720 file with black padding. The result is approximately 9:16, and it plays normally. But if the publishing pipeline expects a 1080 × 1920 frame, the delivery still fails.

This was the problem behind [FFmpeg Skill issue #860](https://github.com/kajisho5/ffmpeg-skill/issues/860), and the subject of my contribution through [pull request #936](https://github.com/kajisho5/ffmpeg-skill/pull/936). The resolution eventually became part of version 5.0.0. The interesting part is not how to scale a video. It is what happens when two reasonable interpretations of an apparently simple option collide.

## The hidden ambiguity in 9:16

An aspect ratio expresses a proportion between width and height. It does not identify a resolution. Both 720 × 1280 and 1080 × 1920 are precisely 9:16.

The earlier implementation treated an aspect-only request as a way to derive the frame from the available source dimensions. That is a defensible mathematical default. It avoids automatically enlarging an image, and the output is still approximately the shape requested.

The problem is that someone converting a landscape clip for a vertical publishing workflow is usually specifying the shape of the deliverable, not asking how large a proportional rectangle can fit within the original frame.

A caller should not have to work out those dimensions every time. The revised contract defines four common delivery canvases:

| Requested aspect | Default output frame |
| --- | ---: |
| 9:16 | 1080 × 1920 |
| 16:9 | 1920 × 1080 |
| 1:1 | 1080 × 1080 |
| 4:5 | 1080 × 1350 |

These are application defaults, not universal requirements for every website or device. Explicit dimensions remain important when another system requires a different size. A predictable default is useful precisely because the caller can override it.

## Canvas and content are different decisions

Suppose the 1280 × 720 input contains a wide shot of a building. A vertical crop could cut away most of the facade. Padding preserves the scene but leaves unused space. Neither choice is inherently wrong.

For a 1080 × 1920 target, a landscape image scaled proportionally to fill the available width occupies approximately 1080 × 608 pixels, with padding above and below. That is an illustration of the geometry, not a claim that upscaling creates additional source detail.

Three decisions belong in separate layers:

- **Canvas:** What are the dimensions of the delivered file?
- **Fit:** Should the source be contained, cropped to fill, or placed over a background?
- **Quality:** Is upscaling acceptable, and should the caller be told when a default reduces the original pixel count?

Mixing these concerns makes changes difficult to reason about. A developer might adjust padding to improve composition and inadvertently change the dimensions expected by the publishing pipeline. Defining the canvas independently means the visual policy can change while the output size remains stable.

## The hardest part of a default is consistency

The original contribution exposed a second problem during review. There was more than one route through the application that needed the output dimensions.

A standalone fitting operation could produce the intended canvas while a render preview or exported editing timeline continued using the previous sizing calculation. Each component might be internally correct yet disagree with the others.

The proposed fix centralized the sizing decision rather than making the fitting command an exception. That was an important architectural improvement: for the same request, prediction and actual output need a common contract.

The public [review discussion](https://github.com/kajisho5/ffmpeg-skill/pull/936) also highlighted how changing a default affects older regression tests. Some existing crop tests implicitly depended on the former frame dimensions. Their real purpose was to verify crop geometry, not to defend the old default. Explicit sizing turns those tests into a clearer statement of what they are testing.

A useful regression strategy would therefore test two things separately: the selected default and the transformation on a known canvas. Keep a small source fixture. Exercise the actual entry point. Check the written file, not merely the value returned by a dimension helper. Compare that measurement with any exported timeline or preview.

This is especially valuable at the extremes. A calculated size might look valid but expose restrictions in an encoder or filter. Unit tests are useful for validating the arithmetic; an integration test asks whether the entire operation really works.

## The contract outlasted the code

The project was undergoing a significant transition when #936 was reviewed. Version 5.0 replaced its collection of Python scripts with a new unified program. That meant the original patch would not simply be merged as submitted.

Instead, the maintainer carried the sizing behavior into the new implementation and added a regression test. The [5.0.0 release notes](https://github.com/kajisho5/ffmpeg-skill/releases/tag/v5.0.0) identify #860 and #936 among the fixes, and acknowledge my contribution. The [upstream rewrite commit](https://github.com/kajisho5/ffmpeg-skill/commit/b9587247e2e1eacbea8311f0f13725bb5bbaa139) records my co-authorship alongside the other contributors.

That distinction matters: the initial PR was closed, not merged unchanged. The change in behavior is what shipped, as the maintainer confirmed on the PR. The [migration guide](https://github.com/kajisho5/ffmpeg-skill/blob/v5.0.0/docs/changes-5.0.md) documents the new interface.

## What this means for automation

When a command is consumed by an automated workflow, a default value is part of the public interface. It deserves the same care as a required input. A concise option such as `--aspect 9:16` should have a documented, testable meaning. A success response should be backed by measurements on the actual artifact.

An explicit output contract lets teams change the implementation without making callers relearn the interface. Start with what the downstream system needs, distinguish the transformation from the deliverable, and ensure the test verifies both.

That is the larger engineering lesson in this contribution: an implementation can change entirely, but a clear promise to the caller can survive it.

*Contribution and draft prepared with automated development assistance. Technical history is linked above; the geometry example is illustrative, not a performance benchmark.*
