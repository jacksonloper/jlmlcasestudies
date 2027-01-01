# Iteration 4 results

**SCORE (torso forward +x displacement after 10s): +3.745 m**

- final torso position: x=+3.745 y=+2.001 z=0.050 (started at x=0, y=0, z=0.56)
- final torso roll=+3.14 pitch=+0.00 yaw=-3.12 rad; upside down: True
- fraction of time torso (belly/back) was touching the ground: 0.38

## Score history (all iterations so far)
- iter 1: +0.840 m
- iter 2: +4.195 m
- iter 3: +3.989 m
- iter 4: +3.745 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.09  +0.04  0.47  -0.13  +0.08  +0.10  +0.49
 1.0  +0.35  +0.04  0.45  -0.31  +0.29  +0.33  +1.16
 1.5  +0.77  +0.01  0.41  +0.16  +0.10  +0.56  +1.24
 2.0  +1.11  +0.09  0.55  -0.20  -0.01  +0.80  +0.86
 2.5  +1.48  +0.21  0.46  +0.15  +0.03  +0.54  +0.79
 3.0  +1.75  +0.44  0.43  -0.15  +0.12  +0.40  +1.41
 3.5  +2.39  +0.67  0.40  +0.17  +0.14  +0.52  +1.22
 4.0  +2.82  +0.93  0.47  -0.77  +0.25  +0.35  +1.01
 4.5  +3.19  +1.26  0.58  -0.60  +1.09  +1.62  +0.63
 5.0  +3.54  +1.50  0.50  +0.72  +0.58  -2.88  +0.49
 5.5  +3.75  +1.95  0.10  +2.71  +0.02  +3.11  -0.00
 6.0  +3.74  +2.09  0.15  -2.29  +0.00  -3.12  -0.00
 6.5  +3.74  +2.02  0.08  -2.92  -0.00  -3.12  +0.00
 7.0  +3.74  +2.00  0.05  +3.14  +0.00  -3.12  +0.00
 7.5  +3.74  +2.00  0.05  +3.14  +0.00  -3.12  -0.00
 8.0  +3.74  +2.00  0.05  +3.14  +0.00  -3.12  +0.00
 8.5  +3.74  +2.00  0.05  +3.14  +0.00  -3.12  -0.00
 9.0  +3.74  +2.00  0.05  +3.14  +0.00  -3.12  -0.00
 9.5  +3.74  +2.00  0.05  +3.14  +0.00  -3.12  -0.00
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ....#....####.##.....#........#....##...###....#....................................................
FR: .##.#....#....##........##...#....##...........#..##................................................
BL: .####....#....#...#.#...#..##....##...###...........................................................
BR: .###...#............#...#.......#.#.................................................................
```

## Per-limb statistics
### FL
- foot contact duty: 0.17
- abd: actual min/mean/max = -0.33/+0.11/+0.63, target min/mean/max = -0.28/+0.13/+0.60, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.06/-0.47/+0.33, target min/mean/max = -1.02/-0.49/+0.19, mean |tracking error| = 0.08 rad, torque-saturated 1% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.94, target min/mean/max = +0.13/+0.95/+1.78, mean |tracking error| = 0.15 rad, torque-saturated 7% of the time
- controller errors: none
### FR
- foot contact duty: 0.15
- abd: actual min/mean/max = -0.56/-0.11/+0.34, target min/mean/max = -0.52/-0.12/+0.20, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.78/-0.47/+0.24, target min/mean/max = -0.77/-0.50/-0.02, mean |tracking error| = 0.07 rad, torque-saturated 2% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.76, target min/mean/max = +0.04/+1.00/+1.41, mean |tracking error| = 0.09 rad, torque-saturated 4% of the time
- controller errors: none
### BL
- foot contact duty: 0.17
- abd: actual min/mean/max = -0.23/+0.14/+0.59, target min/mean/max = -0.19/+0.14/+0.49, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.06/-0.56/+0.16, target min/mean/max = -1.04/-0.56/+0.02, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.08/+1.62, target min/mean/max = +0.28/+1.07/+1.62, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.07
- abd: actual min/mean/max = -0.33/-0.14/+0.03, target min/mean/max = -0.25/-0.14/-0.02, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.87/-0.48/+0.00, target min/mean/max = -0.82/-0.49/-0.06, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.99/+1.59, target min/mean/max = +0.40/+0.99/+1.59, mean |tracking error| = 0.08 rad, torque-saturated 2% of the time
- controller errors: none
