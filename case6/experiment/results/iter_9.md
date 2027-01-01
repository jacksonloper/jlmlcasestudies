# Iteration 9 results

**SCORE (torso forward +x displacement after 10s): -0.040 m**

- final torso position: x=-0.040 y=+0.472 z=0.050 (started at x=0, y=0, z=0.56)
- final torso roll=+3.14 pitch=+0.00 yaw=-1.51 rad; upside down: True
- fraction of time torso (belly/back) was touching the ground: 0.68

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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.03  +0.08  0.47  -0.28  +0.10  -0.03  +0.32
 1.0  +0.19  +0.36  0.49  -0.46  +0.18  -0.50  +0.71
 1.5  +0.22  +0.62  0.42  -0.22  +0.09  -0.64  +0.34
 2.0  +0.27  +0.53  0.48  +0.04  -0.04  -0.61  +0.41
 2.5  +0.42  +0.32  0.50  +0.99  -0.01  -1.51  -0.16
 3.0  +0.12  +0.27  0.33  +2.26  +0.77  -1.86  -0.56
 3.5  -0.06  +0.47  0.08  -2.85  -0.00  -1.51  +0.07
 4.0  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
 4.5  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  -0.00
 5.0  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
 5.5  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  -0.00
 6.0  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
 6.5  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
 7.0  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
 7.5  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
 8.0  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
 8.5  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
 9.0  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
 9.5  -0.04  +0.47  0.05  +3.14  +0.00  -1.51  +0.00
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ..........##...#....#...............................................................................
FR: .#.###...#.....#........###.........................................................................
BL: .##.#.....##..##..##................................................................................
BR: ...#...#.............#...#..........................................................................
```

## Per-limb statistics
### FL
- foot contact duty: 0.07
- abd: actual min/mean/max = -0.23/+0.10/+0.64, target min/mean/max = -0.22/+0.11/+0.60, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.05/-0.52/+0.16, target min/mean/max = -1.06/-0.51/-0.00, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.02/+1.92, target min/mean/max = +0.11/+1.00/+1.87, mean |tracking error| = 0.06 rad, torque-saturated 3% of the time
- controller errors: none
### FR
- foot contact duty: 0.10
- abd: actual min/mean/max = -0.55/-0.13/+0.30, target min/mean/max = -0.44/-0.14/+0.08, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.85/-0.44/+0.08, target min/mean/max = -0.84/-0.44/+0.13, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.88/+1.54, target min/mean/max = +0.04/+0.87/+1.32, mean |tracking error| = 0.05 rad, torque-saturated 1% of the time
- controller errors: none
### BL
- foot contact duty: 0.08
- abd: actual min/mean/max = -0.20/+0.11/+0.50, target min/mean/max = -0.07/+0.12/+0.46, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.95/-0.62/+0.00, target min/mean/max = -0.94/-0.61/-0.18, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.25/+1.74, target min/mean/max = +0.40/+1.24/+1.75, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.06
- abd: actual min/mean/max = -0.62/-0.15/+0.47, target min/mean/max = -0.50/-0.15/+0.28, mean |tracking error| = 0.05 rad, torque-saturated 1% of the time
- hip: actual min/mean/max = -1.12/-0.54/+0.19, target min/mean/max = -1.07/-0.53/+0.16, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = -0.00/+1.06/+1.60, target min/mean/max = +0.04/+1.06/+1.59, mean |tracking error| = 0.05 rad, torque-saturated 2% of the time
- controller errors: none
