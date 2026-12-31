# Glass 3D

Try on glasses and haircuts in 3D on your Mac, using just your webcam.

Your glasses sit on a virtual shop table inside a live video mirror. Pinch a pair with your thumb and index finger, lift it to your face, and let go to wear it. The glasses follow your head as you move.

> **Status:** first demo. It has been tested on photos with a scripted hand, and hand tracking still needs tuning with real people.

## Start it on a Mac

You need a webcam, Google Chrome, Python 3 and an internet connection (the trackers load from the web).

```bash
git clone https://github.com/kylenguyen291/glass-3d.git
```

Open the `glass-3d` folder and double-click **`start.command`**. Your browser opens at `http://localhost:5180`. Click **Turn on camera** and allow access. Close the Terminal window to stop.

Glass 3D runs in the browser with a double-click launcher. It is not a native Mac app yet.

## How to use it

| Do this | What happens |
|---|---|
| Hold up an open hand | A ring shows where your pinch is |
| Pinch over a pair | You pick it up |
| Open your fingers at your face | You wear it |
| Open your fingers anywhere else | It goes back to the table |
| Pinch the pair you are wearing and pull away | You take it off |
| Drag with the mouse | Same as pinching |

If pinches are missed or happen by accident, move the **Pinch sensitivity** slider.

## Try a haircut

Open the **Hair** tab and pick a cut. Your own hair is hidden and the new cut follows your head. You can wear glasses at the same time.

- **Cuts:** Mohican, quiff, undercut, side part 4:6, side part 3:7, middle part 5:5.
- **Colour:** your own hair colour (measured from the video) or six others.
- **Adjust:** length, volume, hairline height, and which side the part is on.

The first cut you pick downloads a 16 MB hair detector.

## Add your own glasses

Drop, paste or choose product photos, several at once.

- **Front view (needed):** straight on, plain background. It becomes the frame and lenses.
- **Side view (optional):** gives the pair its real arms. Add it together with the front view.
- **Angled views:** skipped when there is a front view.

Then set **Frame width** to the width on the product page, so the size on your face is right.

## How it works

1. **Cutout** (`glasses.js`): removes the background, finds the lenses, and reads the arm from a side photo.
2. **Face** (`app.js`): MediaPipe tracks 478 face points. An invisible copy of the head hides the parts of the glasses behind it.
3. **Hand** (`hands.js`): MediaPipe tracks 21 hand points and detects the pinch.
4. **Hair** (`hair.js`): a MediaPipe model finds your hair, which is painted over with nearby skin and background colours. The new cut is drawn as thousands of 3D strands.
5. **3D** (`app.js`): three.js draws the glasses over the same video frame that was tracked.

Face width is estimated from the size of your irises, which are about 11.7 mm wide in most people. It can be off by about 7 mm, so treat it as a guide.

**Privacy:** your video is processed in the browser and is not uploaded.

## Known limits

- The front is a curved cutout with thickness, not a full 3D scan, so it looks flatter from the side.
- Haircuts are a preview of the shape, not a photo-real result.
- Long or wide hair on a busy background leaves a soft blur where it was hidden.
- White frames on white backgrounds cut out poorly.

## Tests

```bash
node --test hands.test.mjs
```

For the cutouts, start the app and open `http://localhost:5180/cutout-test.html`. Two hard cases there are known to fail.

Product notes and next ideas are in [PRD.md](PRD.md).
