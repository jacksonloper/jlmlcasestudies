# Iteration 10 results

**SCORE (torso forward +x displacement after 10s): +0.823 m**

- final torso position: x=+0.823 y=-0.948 z=0.050 (started at x=0, y=0, z=0.56)
- final torso roll=+3.14 pitch=+0.00 yaw=+0.36 rad; upside down: True
- fraction of time torso (belly/back) was touching the ground: 0.56

## Score history (all iterations so far)
- iter 1: +0.840 m
- iter 2: +4.195 m
- iter 3: +3.989 m
- iter 4: +3.745 m
- iter 5: +1.779 m
- iter 6: +1.402 m
- iter 7: -0.658 m
- iter 8: -1.076 m
- iter 9: -0.040 m
- iter 10: +0.823 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.05  +0.01  0.48  -0.28  +0.14  +0.01  +0.50
 1.0  +0.34  -0.14  0.45  -0.47  +0.22  -0.23  +0.78
 1.5  +0.60  -0.29  0.46  -0.17  +0.04  -0.04  +0.97
 2.0  +0.97  -0.52  0.44  -0.07  +0.05  -0.02  +0.83
 2.5  +1.15  -0.61  0.42  +0.03  +0.05  -0.30  +0.52
 3.0  +1.31  -0.56  0.51  +0.89  +0.31  -1.12  +0.28
 3.5  +1.21  -0.87  0.55  +1.49  +1.33  -1.47  -0.22
 4.0  +0.94  -1.02  0.26  -2.11  +0.34  +0.44  -0.93
 4.5  +0.83  -0.96  0.08  -2.91  -0.00  +0.36  -0.10
 5.0  +0.82  -0.95  0.05  +3.13  +0.00  +0.36  -0.00
 5.5  +0.82  -0.95  0.05  +3.14  +0.00  +0.36  +0.00
 6.0  +0.82  -0.95  0.05  +3.14  +0.00  +0.36  -0.00
 6.5  +0.82  -0.95  0.05  +3.14  +0.00  +0.36  +0.00
 7.0  +0.82  -0.95  0.05  +3.14  +0.00  +0.36  +0.00
 7.5  +0.82  -0.95  0.05  +3.14  +0.00  +0.36  +0.00
 8.0  +0.82  -0.95  0.05  +3.14  +0.00  +0.36  +0.00
 8.5  +0.82  -0.95  0.05  +3.14  +0.00  +0.36  +0.00
 9.0  +0.82  -0.95  0.05  +3.14  +0.00  +0.36  +0.00
 9.5  +0.82  -0.95  0.05  +3.14  +0.00  +0.36  +0.00
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ....#....##.#..#....................................................................................
FR: .##.#....#..#..#...##...##...####...................................................................
BL: .####...#....#....#.................................................................................
BR: ............#..#....#...##....#.....................................................................
```

## Per-limb statistics
### FL
- foot contact duty: 0.07
- abd: actual min/mean/max = -0.23/+0.07/+0.52, target min/mean/max = -0.08/+0.07/+0.52, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.94/-0.51/+0.24, target min/mean/max = -1.01/-0.52/-0.04, mean |tracking error| = 0.05 rad, torque-saturated 1% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.89, target min/mean/max = +0.13/+1.01/+1.77, mean |tracking error| = 0.07 rad, torque-saturated 3% of the time
- controller errors: none
### FR
- foot contact duty: 0.14
- abd: actual min/mean/max = -0.53/-0.15/+0.25, target min/mean/max = -0.44/-0.17/+0.08, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.88/-0.47/+0.21, target min/mean/max = -0.85/-0.49/+0.02, mean |tracking error| = 0.05 rad, torque-saturated 1% of the time
- knee: actual min/mean/max = +0.00/+0.99/+1.67, target min/mean/max = +0.04/+0.96/+1.41, mean |tracking error| = 0.08 rad, torque-saturated 4% of the time
- controller errors: none
### BL
- foot contact duty: 0.07
- abd: actual min/mean/max = -0.13/+0.09/+0.48, target min/mean/max = -0.06/+0.09/+0.45, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.91/-0.62/+0.00, target min/mean/max = -0.88/-0.61/-0.04, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.25/+1.67, target min/mean/max = +0.40/+1.25/+1.67, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.06
- abd: actual min/mean/max = -0.47/-0.21/+0.07, target min/mean/max = -0.39/-0.21/-0.17, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.92/-0.53/+0.00, target min/mean/max = -0.92/-0.53/+0.02, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.05/+1.62, target min/mean/max = +0.27/+1.05/+1.59, mean |tracking error| = 0.06 rad, torque-saturated 2% of the time
- controller errors: none
