# Glasses try-on: product notes

**Problem.** Buying glasses from home is hard because you can't see them on your own face.

**Idea.** A video mirror with a shop table in it. Add glasses from product photos, pinch a pair with thumb and index finger, lift it, and put it on.

## In the demo (31 December 2026)
| Feature | How it behaves |
|---|---|
| Live mirror | Webcam, or a photo of your face. Video is processed in the browser and not uploaded. |
| Many pairs at once | All pairs sit on the table. Drop or paste several photos together. |
| Photo to 3D | A front view becomes the frame and lenses. A side view gives the real arms. Angled views are skipped. |
| Pick up by hand | Pinch to grab, move to carry, open fingers near the face to wear, elsewhere to put back. Mouse works too. |
| Wearing | Follows the head, hides behind nose, head and hand. Tinted lenses darken the eyes. |
| Fit | Estimates face width from iris size (about 11.7 mm in most people) and compares it with the frame width. Give or take 7 mm. |
| Adjust | Frame width, height, distance, lens tint, pinch sensitivity. Save a picture. |

## Test pair
DITA Flight 006: 147 mm wide, 52/22-144 (from DITA's product page). Photos stay on the local machine in `samples/` and are not in the repo; without them the pair is simply missing from the table.

## Known limits
- Needs a straight front photo on a plain background.
- White frames on white, and dark lenses in a dark rim on a shadowed background, cut out poorly.
- The front is a curved, layered sheet, not a full 3D scan; extreme side views look flatter than real.
- Pinch and head-turn behaviour has not been tuned on a live person yet.

## Ideas for later
- Paste a shop link and fetch photos and size automatically.
- Compare two pairs side by side.
- Phone version.

## Run and test
Double-click `start.command`. Tests: `node --test hands.test.mjs`, and open `/cutout-test.html`.

## Haircuts (added 2026-12-31)

- Hair tab: Mohican, quiff, undercut, side part 4:6 and 3:7, middle part 5:5, with Vietnamese names; colour, length, volume, hairline and part side.
- Own hair is found by a segmentation model every third frame and painted over; the cut is 3D strands on a head shape (`hair.js`).
- Checked on one stock photo, upright and tilted, with glasses. Not yet checked: live camera, turned heads, long hair, frame rate with the page in front.
- Known weak spot: blur where wide hair is hidden on a busy background.
