# Iteration 6 results

**SCORE (torso forward +x displacement after 10s): +1.402 m**

- final torso position: x=+1.402 y=+0.497 z=0.050 (started at x=0, y=0, z=0.56)
- final torso roll=+3.14 pitch=+0.00 yaw=-2.81 rad; upside down: True
- fraction of time torso (belly/back) was touching the ground: 0.67

## Score history (all iterations so far)
- iter 1: +0.840 m
- iter 2: +4.195 m
- iter 3: +3.989 m
- iter 4: +3.745 m
- iter 5: +1.779 m
- iter 6: +1.402 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.10  +0.03  0.46  -0.14  +0.08  +0.06  +0.51
 1.0  +0.38  -0.08  0.45  -0.22  +0.18  +0.16  +1.01
 1.5  +0.81  -0.32  0.41  +0.38  +0.17  +0.43  +0.90
 2.0  +1.06  -0.27  0.44  +0.00  +0.33  +1.15  +0.60
 2.5  +1.11  -0.15  0.49  +0.33  +0.56  +2.23  -0.10
 3.0  +1.32  +0.26  0.38  +1.69  +0.49  -3.14  +0.65
 3.5  +1.40  +0.50  0.06  -3.05  +0.00  -2.81  -0.04
 4.0  +1.40  +0.50  0.05  -3.14  +0.00  -2.81  +0.00
 4.5  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  +0.00
 5.0  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  +0.00
 5.5  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  -0.00
 6.0  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  -0.00
 6.5  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  -0.00
 7.0  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  -0.00
 7.5  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  -0.00
 8.0  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  -0.00
 8.5  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  -0.00
 9.0  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  -0.00
 9.5  +1.40  +0.50  0.05  +3.14  +0.00  -2.81  -0.00
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .....#...##...#.....#....#..........................................................................
FR: .##.#....#...##########.####........................................................................
BL: .####...##....#.....................................................................................
BR: .###..........#.....#.....#.........................................................................
```

## Per-limb statistics
### FL
- foot contact duty: 0.07
- abd: actual min/mean/max = -0.17/+0.06/+0.44, target min/mean/max = -0.08/+0.06/+0.47, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.08/-0.50/+0.00, target min/mean/max = -1.05/-0.51/+0.05, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.84, target min/mean/max = +0.13/+0.99/+1.77, mean |tracking error| = 0.06 rad, torque-saturated 2% of the time
- controller errors: none
### FR
- foot contact duty: 0.17
- abd: actual min/mean/max = -0.48/-0.15/+0.26, target min/mean/max = -0.44/-0.17/+0.08, mean |tracking error| = 0.04 rad, torque-saturated 1% of the time
- hip: actual min/mean/max = -0.85/-0.49/+0.17, target min/mean/max = -0.81/-0.52/-0.02, mean |tracking error| = 0.05 rad, torque-saturated 4% of the time
- knee: actual min/mean/max = +0.00/+1.08/+1.89, target min/mean/max = +0.04/+1.04/+1.47, mean |tracking error| = 0.06 rad, torque-saturated 3% of the time
- controller errors: none
### BL
- foot contact duty: 0.06
- abd: actual min/mean/max = -0.13/+0.11/+0.41, target min/mean/max = -0.04/+0.11/+0.32, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.05/-0.65/+0.00, target min/mean/max = -1.02/-0.65/-0.20, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.24/+1.64, target min/mean/max = +0.40/+1.24/+1.63, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.06
- abd: actual min/mean/max = -0.35/-0.14/+0.01, target min/mean/max = -0.14/-0.14/-0.14, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.83/-0.53/+0.00, target min/mean/max = -0.86/-0.53/-0.05, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.06/+1.60, target min/mean/max = +0.40/+1.06/+1.59, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- controller errors: none
