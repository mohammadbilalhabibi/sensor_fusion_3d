# When does the camera do more harm than good?

**A 3D object detector for cars, pedestrians and cyclists that uses a LiDAR (a laser scanner that measures distances)
and a camera, written in PyTorch and trained on a laptop. I built it to answer one question: how wrong may the angle
of the camera be before a detector that was trained without a camera would be better?** All data come from KITTI, a
public data set that was recorded from a car in 2011.

**The answer:** for pedestrians the camera is worth 5.5 points of average precision, and this gain is gone when the
camera is turned by only **1.1°** (95 % interval 0.9° to 1.4°). For cars the camera brings just 0.7 points, and they are
gone at **0.7°** (0.4° to 1.1°). For cyclists I found no certain gain. Two things help: training with broken cameras
moves the limit for pedestrians to 3.6° (2.7° to 4.7°), and a small check that needs no labels finds a wrong angle and
brings the gain back. All angle errors are simulated.

![Test drive through a street with pedestrians, three times next to each other: LiDAR only, with a camera whose angle slips from 0 to 3 degrees, and the same with the check that corrects the angle](docs/demo.gif)

A recording from the test data, which no detector was trained on. The angle of the camera slips slowly from 0° to 3°.
Left: LiDAR only. Middle: LiDAR and camera with the wrong angle. Right: the same, but the check corrects the angle.
Boxes: orange = car, blue = pedestrian, green = cyclist. Below: the LiDAR points from above, coloured by what the
camera says about them. This is the recording with the most pedestrians (2011_09_29_drive_0071), and the camera helps
more here than on average (8.1 instead of 5.5 points for pedestrians). Data: KITTI (Geiger et al., IJRR 2013), CC
BY-NC-SA 3.0, with my drawings and the heads of near people blurred.

## Results

<!-- CLEAN:START -->
| 3D average precision in % | Car | Pedestrian | Cyclist |
| --- | ---: | ---: | ---: |
| Rules, nothing learned | 27.5 | 5.6 | 9.1 |
| LiDAR only | 68.3 (68.4, 68.3) | 45.0 (44.6, 45.3) | 58.9 (60.0, 57.9) |
| LiDAR + camera | 69.1 (69.2, 68.9) | 50.5 (50.5, 50.5) | 58.1 (59.9, 56.3) |
| LiDAR + camera, trained with failures | 68.9 (69.0, 68.7) | 50.2 (50.5, 49.9) | 59.3 (59.7, 58.8) |
<!-- CLEAN:END -->

Average precision (AP) says how many objects are found, and how few false alarms there are on the way; 100 is perfect. A
box only counts if it overlaps the labelled 3D box by 70 % (cars) or 50 % (pedestrians, cyclists). These are the values
for KITTI's middle level of difficulty ("moderate") on all 3,769 test frames. I trained every detector twice. The first
number is the mean, the brackets show repeat 1 and repeat 2. The first row is a detector without any learning: it
groups the points and looks at the size of each group. The values are stored with two decimals and rounded once more for
the tables, so the last digit can differ by 0.1 from a direct rounding.

<!-- BREAK_EVEN:START -->
| Camera turned to the side | Car | Pedestrian | Cyclist |
| --- | ---: | ---: | ---: |
| Gain with a healthy camera | +0.7 (+0.5 to +2.3) | +5.5 (+3.6 to +7.4) | −0.8 (−3.8 to +1.8) |
| the same for every repeat | +0.9, +0.6 | +5.8, +5.3 | −0.1, −1.6 |
| **Angle error at which the gain is gone** (from the mean gain of left and right) | **0.7°** (0.4° to 1.1°) | **1.1°** (0.9° to 1.4°) | no certain gain |
| the same for every repeat | 0.7°, 0.6° | 1.2°, 1.1° | – |
| the same for a turn to the right and to the left | 0.6°, 1.4° | 1.1°, 1.2° | – |
| **Angle from which on the camera harms in every repeat** (95 %, mean of left and right) | **1.5°** | **2°** | **1°** |
| My prediction before the test | 6.5° | 1.9° | 1.9° |
<!-- BREAK_EVEN:END -->

I tested 0.25°, 0.5°, 1°, 1.5°, 2°, 3°, 5°, 7.5° and 10° to both sides. For the angle in bold I first average the gain
of both sides and then look where this curve reaches zero, on a straight line between two tested angles. Before that,
places where the gain rises again at a larger angle are averaged out, because a camera that is turned further cannot
help more. For cars the result is not the middle of 0.6° and 1.4°, because a turn to the right costs more: at 1° it is
−1.8 points to the right and +0.2 to the left.

In brackets: the 95 % interval. It comes from 2,000 new test sets, each put together by drawing 10-second pieces of the
recordings at random ([more below](#how-i-made-the-comparison-fair)). The interval of the car's gain is not symmetric:
+0.7 is close to its lower end. The KITTI metric works in 40 steps of recall (the share of the objects that are found).
In about a quarter of the drawn test sets the detector with a camera reaches one step more than the detector without
one, on the real test set both reach the same number ([`results/interval_check.json`](results/interval_check.json),
calculated after the test).

![Gain of the camera against the angle by which it is turned, for cars, pedestrians and cyclists: the gain falls quickly below zero, and more slowly after a training with failures](docs/turned_camera.png)

Above zero the camera helps, below zero it harms. Thick lines are the mean of both repeats, thin lines the single
repeats, the light areas are 95 % intervals. The upper row shows the small angles larger.

<!-- FAILURES:START -->
| Gain or loss compared with LiDAR alone, in points | Car | Ped. | Cyc. | Car (trained with failures) | Ped. (trained with failures) | Cyc. (trained with failures) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **3,769 test frames** |  |  |  |  |  |  |
| nothing is broken | +0.7 | +5.5 | −0.8 | +0.5 | +5.2 | +0.3 |
| camera switched off | −2.3 | −11.3 | −1.1 | +0.4 | −0.8 | 0.0 |
| camera turned by 3° to the left or right (mean) | −3.4 | −11.8 | −18.9 | −0.5 | +1.1 | −1.9 |
| the same, angle corrected by the check | +0.7 | +5.1 | −0.6 | +0.5 | +5.5 | +0.5 |
| nothing is broken, angle corrected by the check | +0.7 | +5.0 | −0.6 | +0.5 | +5.5 | +0.5 |
| **1,257 test frames** |  |  |  |  |  |  |
| nothing is broken | +0.4 | +4.7 | −0.8 | +0.9 | +4.9 | +0.8 |
| picture 0.1 s too old † | 0.0 | +0.9 | −1.1 | +0.2 | +4.3 | +2.3 |
| picture 0.3 s too old † | −1.2 | −6.2 | −13.8 | −0.4 | +1.1 | 0.0 |
| picture stands still (mostly 1 s old) † | −3.4 | −16.4 | −15.2 | −0.6 | −1.4 | −0.2 |
| black picture † | −10.8 | −36.2 | −19.0 | −2.5 | −9.5 | +0.6 |
| only noise † | −12.9 | −37.6 | −22.3 | −2.8 | −10.4 | −0.5 |
| out of focus † | −2.2 | −7.3 | −10.1 | −0.1 | +2.6 | −0.1 |
| 1/16 of the light † | +0.1 | +2.0 | −0.3 | +0.1 | +4.0 | +2.3 |
| 16 times the light † | +0.6 | +2.6 | −1.0 | +0.2 | +3.4 | +0.8 |
| camera 10 cm to the left or right (mean) | +0.7 | +4.1 | −1.3 | +0.5 | +4.9 | +0.8 |
| camera 20 cm to the left or right (mean) | +0.6 | +0.7 | −3.0 | +0.3 | +4.2 | +0.3 |
| camera 50 cm to the left or right (mean) | −0.6 | −10.6 | −12.5 | −0.2 | +1.4 | 0.0 |
| both detectors with 32 instead of 64 lasers † | +2.0 | +6.9 | +3.4 | +2.1 | +5.0 | +2.4 |
| both detectors with 16 instead of 64 lasers † | +3.3 | +8.2 | +9.7 | +3.1 | +6.4 | +5.0 |
| both detectors with 8 instead of 64 lasers † | +4.3 | +6.6 | +7.5 | +4.0 | +3.9 | +6.6 |

† The detector that was trained with failures never saw this kind of failure. In its training the camera was off in 20 % of the frames, and in 30 % it was turned to the side by up to 5° (in half of these cases by less than 1°), tilted by about 0.3° and moved by about 10 cm at the same time. The other detector learned only with a healthy camera. Both continued from the LiDAR-only network, for which the camera is always off. No detector was trained with fewer than 64 lasers.
<!-- FAILURES:END -->

![Failures of the camera as points with intervals, compared with LiDAR alone](docs/all_failures.png)

Points are the mean of both repeats, light bars are 95 % intervals. For "turned by 3°, corrected" the bar goes from the
lowest to the highest end of the intervals for left and right, so it is a little too wide.

For the late picture I used the pictures that KITTI recorded just before each frame. Five of the 1,257 frames are the
second or third picture of their recording, so there is none from 0.3 s before; they get the oldest one there is. For
the standing picture I used the newest other test frame of the same recording that is 1 to 10 s older. 57 frames have
none and keep their own picture.

A camera that is "turned to the right" points further to the right than its calibration says.

## Findings

All gains and losses in this section are compared with LiDAR alone, in points of average precision.

- **The camera helps pedestrians most, and all classes more when lasers are missing.** Pedestrians gain 5.5 points,
  cars only 0.7. For cyclists I found no certain gain: both repeats show a small loss, but the interval includes zero.
  On the 472 development frames (104 cyclists in 4 recordings) the camera even costs 8.5 and 5.9 points for cyclists
  (mean −7.2, interval −16.7 to −1.8; [`results/development.json`](results/development.json), calculated after the
  test). If only 16 of the 64 lasers are left, the camera adds 3.3 points for cars, 8.2 for pedestrians and 9.7 for
  cyclists. But all detectors were trained with 64 lasers. A LiDAR-only detector that learned with 16 lasers would
  probably lose less, and then the camera could be worth less than here. The distance gives no clear answer:
  pedestrians gain 5.1 points up to 15 m, 6.3 from 15 to 30 m and 3.3 beyond 30 m, where LiDAR alone reaches only 13.4
  ([`results/test_clean.json`](results/test_clean.json)).
- **About one degree is enough to lose the gain.** One degree moves the picture by 12.6 pixels. A pedestrian at 20 m
  is about 22 pixels wide. From 1.5° (cars), 2° (pedestrians) and 1° (cyclists) on, the detector with a camera is
  certainly worse than the one without it: the 95 % interval is below zero in both repeats (mean of a turn to the left
  and to the right; for cars and a turn to the left alone this begins at 3°). At 3° it is 11.8 points worse for
  pedestrians and 18.9 for cyclists.
- **My prediction was too high.** I had expected 1.9° for pedestrians and 6.5° for cars. For pedestrians it was 1.7
  times too high and outside the measured interval (0.9° to 1.4°). For cars I was completely wrong. My rule only asked
  when the points of an object lose their own score. It did not ask how small the gain is that can be lost, nor what
  the wrong scores on the background do. Cars do lose little: even at 10° the detector is only 6.7 points worse than
  LiDAR alone.
- **A useless picture is worse than no picture.** If the camera is switched off (all scores are zero), the detector is
  11.3 points worse than LiDAR alone for pedestrians (11.9 on the 1,257 frames of the broken pictures). With a
  completely black picture it is 36.2 points worse, because the image network still gives an answer for every pixel.
  Black pictures and noise are certainly worse than a switched-off camera for all three classes, a picture that stands
  still only for cyclists. With a picture that is blurred or 0.3 s late, the detector found pedestrians better than
  with the camera off in both repeats (not certain, the intervals include zero), and cyclists certainly worse.
- **But a turned camera should not be switched off too early.** The 1.1° and 0.7° compare with a detector that was
  trained without a camera. If only the camera of the same detector can be switched off, this pays from about 2.9° for
  pedestrians (2.1° to 3.7°), 2.4° for cars (1.2° to 3.1°) and 0.3° for cyclists (0° to 1.1°). I calculated this and
  the comparison above after the test ([`results/camera_off.json`](results/camera_off.json)).
- **Training with failures makes the camera safer and costs little.** With a healthy camera this detector is almost as
  good as the other one (pedestrians +5.2 instead of +5.5). It keeps a gain for pedestrians up to 3.6° (2.7° to 4.7°),
  and a certain harm begins only at 7.5°. Both are much less certain without the recording with the most pedestrians
  ([see below](#how-i-made-the-comparison-fair)). When the camera is off, it is almost as good as LiDAR alone (−0.8,
  interval −1.5 to +0.2; on the 1,257 frames of the broken pictures −1.8, −3.7 to 0.0, but not certain in the single
  repeats). But it is not immune: with a black picture it is still 9.5 points worse for pedestrians.
- **The angle can be corrected without labels.** The check compares jumps in the LiDAR distances with vertical edges
  in the picture and tries corrections of up to 6° to each side. It adds up the last five test pictures of a
  recording; if it is not sure, the camera is ignored. I chose its fixed numbers on training and development frames,
  before the first test frame was converted. I tested it with simulated errors of 0° and of 3° to both sides. It was
  sure in 97.8 % of the cases, and then the remaining error was at most 0.5° in 99.8 % of them. On the 472 development
  frames it was worse: sure in 89.8 %, and 3.2 % of these sure decisions were wrong by more than 1°
  ([`results/watch.json`](results/watch.json)). With the check, a camera turned by 3° gives +5.1 points for
  pedestrians instead of −11.8, and a healthy camera +5.0 instead of +5.5. These two are almost the same test, because
  only the range of the tried angles moves. KITTI's own calibration counts as the truth here, although it may have a
  small error itself.
- **Old pictures are a problem, too.** A picture that is 0.1 s late takes away most of the gain for pedestrians (+0.9
  instead of +4.7). With 0.3 s the detector is 6.2 points worse than LiDAR alone. A very dark or very bright picture
  also took away about half of the gain for pedestrians (+2.0 and +2.6), but it did far less harm than 0.3 s.
- **Left and right are not the same.** For cars the gain is gone at 0.6° to the right, but only at 1.4° to the left.
  From 1.5° on, cyclists lose more when the camera is turned to the right (22.9 points at 3°, against 15.0 to the
  left). I do not know the reason.

## How it works

1. **Image network.** A small segmentation network (LRASPP with MobileNetV3, trained on everyday
   photos by torchvision) looks at the picture once. I keep it frozen and only replace its last layer
   by an own one with 845 numbers. It gives five scores per image cell: background, car, other vehicle,
   person, cyclist. Its training needs no labelled pixels: a LiDAR point inside a labelled 3D box says
   what its pixel shows.
2. **Painting.** Every LiDAR point is projected into the picture and takes over the five scores of its
   pixel. This is the idea of PointPainting. The detector learns whether to trust them.
3. **From points to cells.** A small network looks at every point (position, height, reflectivity, camera
   scores), first alone and then together with the strongest values of its 0.2 × 0.2 m cell. The maximum, the
   mean and the number of the points describe the cell. There is no limit on the number of points.
4. **Bird's-eye-view network.** A convolutional network with three resolutions looks at the 51 × 51 m
   in front of the car from above. For every 0.4 m cell it answers: is this the centre of a car,
   pedestrian or cyclist, how large is the box, which way does it point, and how well will it fit?
   This detector has 1.73 million weights; the frozen image network has 3.2 million more.
5. **LiDAR only** is the same network. Its five camera columns are always zero. So the comparison
   shows what the camera adds, and not the difference between two architectures.

A wrong angle needs no new pictures: the scores are looked up beside the right pixel, by 12.6 pixels
per degree in the middle of the picture.

Not taken from a library or another project: the converter, the geometry (rotated boxes and their overlap), the KITTI
metric, the detector, its loss, the training, the failures, the statistics and the check at run time. PyTorch does the
gradients, torchvision delivers the image network, OpenVINO and ONNX Runtime run the finished networks.

### How good are the camera scores?

The new last layer was fitted on 1,200 training frames. The first table counts **all LiDAR points**, also all
of the background, in 120 development frames from 13 recordings that the layer never saw. Only points for which the
labels give no clear answer are left out, for example at the lower edge of a box.

<!-- NEW_DRIVES:START -->
| Average precision in %, all points | Points of this kind | Before the fit | After the fit |
| --- | ---: | ---: | ---: |
| person or cyclist | 22,379 | 57.4 | 74.6 |
| vehicle | 184,457 | 79.0 | 87.3 |
| person, not cyclist | 15,313 | 69.9 | 66.6 |
| cyclist | 7,066 | 9.1 | 26.5 |
<!-- NEW_DRIVES:END -->

The original network does not know the kind "cyclist". For it I added its scores for bicycle and motorbike, so the
points on the rider, whom it calls a person, count against it. For vehicles I added its scores for car, bus and train.

The new layer finds vehicles and cyclists better, but in these frames it finds people on foot a little worse than the
original network.

The second table is about the 1,200 training frames themselves. It counts **only a selection of points**: at most 160
background points per frame and at most 80 of every other kind. All three columns use the same points.

<!-- HELD_OUT:START -->
| Average precision in %, chosen points | Before the fit | Layer knows the drive | Layer does not know it |
| --- | ---: | ---: | ---: |
| person or cyclist | 90.6 | 96.9 | 95.2 |
| vehicle | 93.9 | 97.7 | 96.5 |
| person, not cyclist | 83.8 | 93.4 | 88.0 |
| cyclist | 37.7 | 76.0 | 51.9 |
<!-- HELD_OUT:END -->

The two tables cannot be compared with each other. Average precision is higher when less background is counted; even
the original network, which was fitted on neither, has a much higher value in the second table.

For cyclists the new layer is far too good on recordings that it knows: 76.0 instead of 51.9 (37.7 before the fit).
What I did about it is described in the next section. For people on foot the two tables disagree about the new layer:
69.9 → 66.6 in the first, 83.8 → 88.0 on unknown recordings in the second. The first value comes from only 120 frames.

### How fast is it?

One frame after the other on my laptop, from the picture and the points in memory to the list of boxes. The points were
already cut to what the camera sees. The networks run with OpenVINO.

<!-- SPEED:START -->
| Milliseconds per frame | Median | 95 % are faster than | Image network | Detector | Everything else |
| --- | ---: | ---: | ---: | ---: | ---: |
| Graphics unit in the processor (Iris Xe) | 255 | 294 | 210 | 32 | 11 |
| Processor (Core i7-1165G7) | 248 | 286 | 169 | 70 | 9 |
<!-- SPEED:END -->

The check of the angle is not included. On one core it needs 82 ms per picture (median), with reading the files.

This is about 4 frames per second. A LiDAR like the one of KITTI turns 10 times per second, so it is too slow for a real
car. Most of the time goes into the image network. I did not make it faster, because the question of this project does
not depend on it.

## How I made the comparison fair

- **No common recordings.** The KITTI frames are single pictures from 141 recordings. Neighbouring
  pictures show the same cars, so I split by recording: 80 for training, 16 for decisions, 45 for the
  test. Recordings of the same day may still pass the same place, as in the usual KITTI split. The test
  set is the usual KITTI validation split with all of its 3,769 frames. Every network was tested once.
- **A plan before the test.** The number of repeats and the rule for the test frames were written down before the
  first test ([`results/test_plan.json`](results/test_plan.json)). The failures and their strength are in
  [`fusion3d/study.py`](fusion3d/study.py) and [`fusion3d/faults.py`](fusion3d/faults.py), which did not change after
  the first test. I changed the plan twice, both times before any detector had seen a test frame: first the time of
  the decision, because no detector would have been ready at the planned time, and what is left out if something is
  missing (in the end nothing was). Then the angles: my prediction for cars was 6.5°, but the largest angle in the
  plan was 5°, so I added 7.5° and 10°. [`results/before_test.json`](results/before_test.json) holds the checksums of
  the plan, the prediction, the settings, the weights of repeat 1 and the code in `fusion3d/` from before the first
  test, and [`results/test_log.json`](results/test_log.json) says when each detector saw the test frames for the first
  time. The image network had computed its scores for these frames earlier on the same day, and the check its curves,
  both without labels. All these times come from my own computer, and the files enter the repository together with the
  results, so a reader cannot check the order independently.
- **Two complete repeats.** The same detector trained twice does not reach the same numbers: my two LiDAR-only
  detectors differ by 0.1 points for cars, 0.7 for pedestrians and 2.1 for cyclists. So all trainings of the detectors
  run twice, with different random numbers. The image network with its last layers and the settings for turning
  answers into boxes are the same in both repeats, so the repeats do not show how much these matter. I chose these
  settings on the 472 development frames with the LiDAR-only network from which repeat 1 starts, so they were made for
  none of the compared detectors ([`results/settings.json`](results/settings.json)). In each repeat one LiDAR-only
  network is trained first, and then all three detectors continue from its weights, with the same frames, the same
  random changes and the same number of steps. I only compare detectors of the same repeat.
- **What else differs between the repeats.** The download was still running when I began, so the first network of
  repeat 1 learned from 1,098 frames until step 2,358, from 1,800 until step 7,312 and only then from all 3,240. Part
  of it ran on the processor (next point), and I changed the training program three times while it was learning. The
  six detectors that are compared learned from all 3,240 frames with the same final program.
- **Processor and graphics card.** The trainings ran partly on the processor and partly on the small graphics card of
  the laptop (NVIDIA MX350). Before the change I wrote down how much the two may differ and compared them on the same
  three batches: the parts of the loss differ by at most 0.002 %, the gradient by 0.22 %, the mean loss of 20 steps by
  0.005 % ([`results/device_check.json`](results/device_check.json)). The first 7,312 steps of repeat 1 ran on the
  processor, the other 30,688 steps of both repeats on the graphics card
  ([`results/training.json`](results/training.json)).
- **No scores that are too good.** The last layer of the image network knows the pictures it was fitted on. For the
  same cyclist points it reaches an average precision of 76.0, but only 51.9 if their recordings were left out of the
  fit ([second table above](#how-good-are-the-camera-scores)). A detector that learns from such scores would trust the
  camera too much. So I fitted four more last layers, each without one quarter of the training recordings. A training
  picture gets its scores only from the layer that never saw its recording.
- **Honest uncertainty.** Pictures taken within a few seconds are not independent. The intervals come from a bootstrap
  that draws blocks of 10 seconds, always the same ones for both detectors. They cover the choice of the pictures, not
  the luck of a training; two repeats are too few to calculate that part. So I only say that the camera harms from a
  certain angle on if the interval is below zero in both repeats. A gain of a healthy camera only counts as certain if
  its interval is above zero and both repeats show a gain. I added this second rule after the test of repeat 1, before
  repeat 2 was tested. The intervals, the angles and the numbers for the one recording (next point, and the 8.1 below
  the animation) use a slightly simplified average precision with 400 score limits. For the values in this text, this
  changes the gains with a healthy camera by about 0.1 points and the angles by at most 0.1°
  ([`results/interval_check.json`](results/interval_check.json)). I did not compare the ends of the intervals.
- **One recording with many pedestrians.** The recording 2011_09_29_drive_0071 holds 47 % of all pedestrians that
  count in the test. If whole recordings are drawn instead of blocks, the intervals for pedestrians are wider: +1.3 to
  +7.3 for the gain and 0.7° to 1.5° for the angle (trained with failures: 1.3° to 7.1°). Without this recording the
  gain is smaller, +3.1 (+1.0 to +5.5), but it is gone at the same angle, 1.1° (0.7° to 1.8°). The certain harm then
  begins at 3° and not at 2°. For the detector that was trained with failures the gain then ends at 3.4° instead of
  3.6°, but this is very uncertain (1.5° to more than 10°), and at no tested angle is the harm certain. I calculated
  these numbers after the test ([`results/without_one_drive.json`](results/without_one_drive.json)).
- **A prediction before the test.** I measured on training frames at which angle the points of an object
  lose half of their score for the right kind, and wrote this down as my prediction of the angle at which
  the gain is gone ([`results/prediction.json`](results/prediction.json)).
- **The metric is checked.** My version of the KITTI metric gives the same values as KITTI's own C++ program, compiled
  with a small replacement for the Boost geometry library: on all 3,769 test frames the largest difference is below
  0.0001 points ([`results/metric_check.json`](results/metric_check.json), made by `scripts/check_metric.py`). A test
  compares my overlap of rotated boxes with the library shapely.

## Run it

You need Python 3.12 or newer. I tested this on Windows 11 with Python 3.12. The tests, the C++ program and the demo
also run on Ubuntu 24.04 in the automatic checks of this repository; the training never ran there. The detectors of repeat
1 and six sample frames are in this repository. The image network would make it too large: the first start of the demo
loads the original from torchvision (13 MB) and puts my own last layers into it (`scripts/image_network.py`). The
result is the same file, byte for byte, as in my tests.

```bash
python3 -m venv .venv             # Windows: python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python demo.py                    # pictures in output/: LiDAR only, with camera, with a camera turned by 2 degrees
python demo.py --yaw 3            # the same with 3 degrees
```

The six sample frames were picked by a rule and not by their look: test frames that show at least one car, one
pedestrian and one cyclist, but nobody nearer than 20 m and no vehicle nearer than 15 m, so that faces and number plates
cannot be recognised (`scripts/sample_frames.py`).

On Linux without a graphics card, add `--extra-index-url https://download.pytorch.org/whl/cpu` to the `pip` command.
Otherwise it loads several GB for NVIDIA cards.

Tests:

```bash
pip install -r requirements-dev.txt
pytest                            # about a minute, needs no data
```

Everything from the beginning needs 23 GB of downloads (14 GB with `--front-only`) and about 10 GB of disk space. On
my laptop (Intel Core i7-1165G7, 8 GB of memory, NVIDIA MX350 with 2 GB) the trainings took 8.8 hours, the test runs
4.6 hours, and the image scores and the statistics about 4 more (estimated). The training uses the processor unless
you add `--device cuda`. That needs a PyTorch with CUDA that supports your card: the version in `requirements.txt` has
no ready-made package for my MX350, so I used PyTorch 2.7.0 with CUDA 11.8 in a second environment with Python 3.9 (a
small start script replaced two things that 3.9 does not have). On the processor alone the trainings would take about
13 hours (calculated from the times in my logs).

The converter deletes the raw files while the download runs, so start it in a second terminal. The files
`results/prediction.json`, `results/test_log.json` and `results/before_test.json` belong to my own run: move them
away first.

```bash
pip install -r requirements-dev.txt openvino==2026.5.1    # OpenVINO is optional, it uses an Intel graphics unit

python -m fusion3d.download small            # labels, calibration, lists (33 MB)
python -m fusion3d.download frames           # LiDAR and images, 21 GB (or --front-only: 12 GB)
python -m fusion3d.convert --watch --delete-raw    # second terminal: keeps only what the camera sees, 4 GB
python -m fusion3d.download before           # earlier pictures for the late camera, 2 GB

python -m fusion3d.fit_readout               # last layer of the image network
python -m scripts.image_network --split      # stores this layer for the repository
python -m fusion3d.store_scores              # image scores of all frames
python -m fusion3d.store_scores --pictures late_100 late_300 frozen black noise blurred dark bright
python -m fusion3d.train --all               # all trainings of the study; --device cuda for a graphics card
python -m fusion3d.publish                   # weights with 16 bits for weights/

python -m fusion3d.predict                   # my prediction, before the test
python -m fusion3d.watch --frames dev        # the check that finds a turned camera, on the development frames
python -m fusion3d.watch --frames test       # the same on the test frames
python -m scripts.speed --part same          # only with OpenVINO: does it find the same objects as PyTorch?
python -m scripts.speed --part time          # only with OpenVINO: milliseconds per frame, close other programs first
python -m scripts.speed --part check         # the same for the check that finds a turned camera
python -m fusion3d.study                     # all detectors on the test split, with all failures
python -m fusion3d.measure                   # statistics
python -m scripts.one_drive                  # the same without the recording that holds 47 % of the pedestrians
python -m scripts.camera_off                 # broken pictures and a turned camera against a switched-off camera
python -m scripts.interval_check             # how good is the simplified average precision of the intervals?
python -m scripts.development                # the gain of the camera on the development frames
python scripts/check_metric.py --detections data/detections/test/fusion_1/clean.npz     # my metric against KITTI's own
python -m scripts.figures                    # charts
python -m scripts.fill_readme                # tables in this file
```

`check_metric.py` compiles KITTI's program and needs the Visual Studio 2019 build tools or g++. Five scripts are not
in the list, because their results are part of the repository: `describe_split.py` (`split.json`),
`choose_settings.py` (`settings.json`), `decide_test.py` (`test_plan.json`), `sample_frames.py` (`examples/`) and
`animation.py` (`docs/demo.gif`, loads more KITTI data). The data folder is `./data`; the environment variable
`FUSION3D_DATA` names another one. Without OpenVINO the finished networks run with PyTorch on the processor; the
results stay the same.

### C++

[`cpp/`](cpp) holds a small C++17 program that does everything after the image network without Python: it paints the
points with the stored image scores, sorts them into cells, runs the exported network with ONNX Runtime and turns the
answers into boxes. A test compares it with the Python version: it finds the same objects, and the numbers of the boxes
and the scores differ by less than 0.002.

```bash
pip install -r requirements-dev.txt         # ONNX Runtime
cmake -S cpp -B cpp/build                   # needs CMake 3.16 and a C++17 compiler
cmake --build cpp/build --config Release
pytest tests/test_cpp.py
```

To try it on a sample frame, run `python demo.py` once (it stores the image scores), set the environment
variable `FUSION3D_DATA` to `examples` and call `python -m fusion3d.export --model fusion_1 --frame 1640`.
This writes the network and the frame to `examples/onnx/`, and
`detect <onnxruntime library> examples/onnx/fusion_1.onnx examples/onnx/001640.frame --yaw 3` prints the objects
of a camera that is turned by 3 degrees. The program is in `cpp/build/`, with Visual Studio in `cpp/build/Release/`.
The ONNX Runtime library is part of the Python package; this command prints where it is:

```bash
python -c "import onnxruntime, pathlib; print(*pathlib.Path(onnxruntime.__file__).parent.glob('capi/*onnxruntime.*'))"
```

## Limitations

- KITTI was recorded in 2011 in and around one city, by day and in good weather. My results say nothing
  about rain, night or another car.
- My detector is small and weaker than published ones. This table uses the old rule with 11 recall points, because the
  model table of [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), from which I took the values of the other two,
  uses it (3D AP, moderate, same KITTI validation split):

<!-- PUBLISHED:START -->
| 3D average precision in %, 11 recall points | Car | Pedestrian | Cyclist |
| --- | ---: | ---: | ---: |
| This project, LiDAR only | 66.4 | 47.3 | 59.1 |
| This project, LiDAR + camera | 66.9 | 51.2 | 58.5 |
| SECOND, trained by OpenPCDet | 78.6 | 53.0 | 67.2 |
| PointPillars, trained by OpenPCDet | 77.3 | 52.3 | 62.7 |
<!-- PUBLISHED:END -->

  The others learned from all 3,712 training frames; I kept 472 of them for my decisions. A stronger LiDAR detector may
  gain less from a camera.
- The wrong angle is simulated: I turn the calibration, not the real camera. A camera that is really turned would also
  see another part of the scene. I only tested a turn to the side and a shift, not a camera that nods or rolls.
- The detectors with a camera learned 10,000 steps without it and only the last 3,000 steps with it
  ([`results/training.json`](results/training.json)). A detector that has the camera from the beginning could gain more
  from it, and also lose more when the angle is wrong. In this second phase the highest learning rate was only half as
  large for all three detectors (0.0015 instead of 0.003). I chose this before the study, after a short trial with 386
  frames in which the 3D average precision of cars on 84 development frames fell for a while from 51 to 15 (seen from
  above it stayed above 70).
- For the old pictures I did not correct the movement of the car between the picture and the LiDAR (about 4 m in 0.3 s
  at 50 km/h). A real system can do this and would then probably lose less.
- Two repeats are few. They agree in the main results, but they cannot show how much the luck of a training can change.
- Nobody else has reviewed this project yet.
- One way of fusing (painting) was tested. Other architectures can react differently.
- A real system would also track objects over time, which hides single mistakes.

## What I would do next

1. Notice a useless picture (black, only noise, standing still) and switch the camera off, because this harms most.
2. More repeats, to measure the luck of a training too.
3. A second data set with rain and night, for example nuScenes.
4. A second way of fusing that can look around the projected point, to see whether it forgives larger angles.
5. A camera that is really turned, instead of a changed calibration.

## Sources

- **Data:** A. Geiger, P. Lenz, R. Urtasun, *Are we ready for autonomous driving? The KITTI vision
  benchmark suite*, CVPR 2012, and A. Geiger et al., *Vision meets robotics: The KITTI dataset*, IJRR 2013.
  Licence CC BY-NC-SA 3.0, loaded from the [Registry of Open Data on AWS](https://registry.opendata.aws/kitti/).
- **Fusion by painting points:** S. Vora et al., *PointPainting: Sequential fusion for 3D object
  detection*, CVPR 2020.
- **Objects as points on a map:** H. Law, J. Deng, *CornerNet*, ECCV 2018; X. Zhou et al., *Objects as
  points*, 2019; T. Yin et al., *Center-based 3D object detection and tracking* (CenterPoint), CVPR 2021.
- **Points to cells without a hand-made description:** A. Lang et al., *PointPillars*, CVPR 2019.
- **Pasting objects into other frames:** Y. Yan et al., *SECOND*, Sensors 2018.
- **Overlap in the loss:** Z. Zheng et al., *Distance-IoU loss*, AAAI 2020.
- **Image network:** A. Howard et al., *Searching for MobileNetV3*, ICCV 2019, weights from torchvision.
- **Checking the calibration while driving:** J. Levinson, S. Thrun, *Automatic online calibration of
  cameras and lasers*, RSS 2013.
- **Values of SECOND and PointPillars in the table above, and the lists of the usual KITTI split:**
  [OpenPCDet](https://github.com/open-mmlab/OpenPCDet).
- **Broken sensors on KITTI:** Y. Dong et al., *Benchmarking robustness of 3D object detection to common
  corruptions*, CVPR 2023 (KITTI-C).
- A similar project that detects objects with a painted point cloud on KITTI:
  [rezatorabi13/Autonomous-driving](https://github.com/rezatorabi13/Autonomous-driving). I share no code with it.

The code is under the [MIT licence](LICENSE). The trained weights, the sample frames and the animation are not: they come
from KITTI and are under CC BY-NC-SA 3.0, which does not allow commercial use. Data, weights and licences in detail:
[`docs/LICENSES.md`](docs/LICENSES.md).
