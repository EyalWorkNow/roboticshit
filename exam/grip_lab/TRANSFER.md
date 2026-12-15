# A third weight between two learned grips

[Watch the 38-second run](Grip-transfer.mp4) · [Nine trial records](transfer.csv) · [Simulation and controls](../../isaac/FRAGILE_GRIP.md)

The video is a continuous screen capture of an isolated local Grip Lab session with an explanatory panel added after recording. The G1 arm follows a scripted route. MuJoCo simulates contact between the jaws, package and table. The test concerns the choice of grip force.

## Reproduce the decision change

Start with empty memory. Set width to 52 mm, friction to 0.67 and the damage limit to 2.90 N. Keep these three controls fixed until the last step.

1. Select 190 g and press **Recall only**. There is no learned response.
2. Set 150 g and press **Learn & verify**. The model stores 1.4145 N per jaw.
3. Return to 190 g and press **Recall only**. A single example still provides insufficient support.
4. Set 230 g and press **Learn & verify**. The second example supplies 2.2195 N.
5. At 190 g, press **Recall only** again. Equal RBF activations yield 1.817 N. The package arrives intact. The network still has two units and the search time is zero. All methods perform the initial sensing stroke.
6. Retrieve the 150 g grip again. Finally set 190 g and reduce friction to 0.50. The model abstains because the new contact signal lies outside the learned range.

The 190 g example received no force label. The motion was attempted in sensing mode before both lessons. This tests interpolation and retention. Both a fixed 1.80 N and a fixed 2.22 N also delivered all three weights at friction 0.67. In a separate sweep of 155 through 225 g in 5 g increments, the frozen network, a line through the two learned commands and a fixed 2.22 N each passed all 15 trials.

## Independent random controls

[Open-range results](open-range.csv) include one learning attempt and one analytical attempt per product. Draw 60 independent four-integer settings using NumPy default_rng(1612), one inclusive uniform draw per control in the order of BOUNDS in fragile_grip.py. Start with a fresh TaskMemory for each setting. Run the learn and friction modes of benchmark_fragile_grip.run on fresh copies.

The learning controller delivered 35 of 60 intact. The measured-friction rule delivered 34. The single additional success provides little evidence of a performance advantage. Both damaged all 17 products whose configured threshold was below the ideal static per-jaw demand of weight divided by twice the friction coefficient. Both also damaged eight products above that bound. This sample allows independent combinations of mass, width, friction and damage threshold. The original 36-product benchmark linked the threshold to static demand so each product had a usable range.
