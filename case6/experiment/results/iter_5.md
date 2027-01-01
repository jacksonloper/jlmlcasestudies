# Iteration 5 results

**SCORE (torso forward +x displacement after 10s): +1.779 m**

- final torso position: x=+1.779 y=-0.394 z=0.050 (started at x=0, y=0, z=0.56)
- final torso roll=+3.14 pitch=+0.00 yaw=-0.29 rad; upside down: True
- fraction of time torso (belly/back) was touching the ground: 0.75

## Score history (all iterations so far)
- iter 1: +0.840 m
- iter 2: +4.195 m
- iter 3: +3.989 m
- iter 4: +3.745 m
- iter 5: +1.779 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.11  +0.02  0.46  -0.16  +0.12  +0.10  +0.71
 1.0  +0.49  -0.20  0.47  -0.15  +0.19  +0.21  +1.26
 1.5  +0.87  -0.46  0.46  +0.74  -0.11  +1.36  +0.94
 2.0  +1.26  -0.57  0.44  +0.70  -0.41  +2.62  +1.26
 2.5  +1.51  -0.52  0.32  +2.60  -0.89  -2.69  -0.14
 3.0  +1.56  -0.49  0.31  -2.87  -0.99  -1.37  +0.36
 3.5  +1.78  -0.40  0.05  +3.13  +0.00  -0.29  -0.00
 4.0  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  -0.00
 4.5  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  -0.00
 5.0  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  -0.00
 5.5  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  +0.00
 6.0  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  +0.00
 6.5  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  +0.00
 7.0  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  +0.00
 7.5  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  +0.00
 8.0  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  +0.00
 8.5  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  +0.00
 9.0  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  +0.00
 9.5  +1.78  -0.39  0.05  +3.14  +0.00  -0.29  +0.00
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ..#......#..........................................................................................
FR: .##.#....#######..##................................................................................
BL: .####....#..........................................................................................
BR: .###...#......#....##...............................................................................
```

## Per-limb statistics
### FL
- foot contact duty: 0.03
- abd: actual min/mean/max = -0.13/+0.07/+0.53, target min/mean/max = -0.08/+0.07/+0.57, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.00/-0.50/+0.11, target min/mean/max = -1.04/-0.50/+0.14, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.00/+1.75, target min/mean/max = +0.13/+1.00/+1.77, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.11
- abd: actual min/mean/max = -0.60/-0.15/+0.23, target min/mean/max = -0.52/-0.15/+0.12, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.83/-0.47/+0.11, target min/mean/max = -0.84/-0.48/-0.02, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.98/+1.71, target min/mean/max = +0.04/+0.96/+1.41, mean |tracking error| = 0.05 rad, torque-saturated 2% of the time
- controller errors: none
### BL
- foot contact duty: 0.05
- abd: actual min/mean/max = -0.17/+0.13/+0.45, target min/mean/max = -0.07/+0.13/+0.50, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.06/-0.63/+0.00, target min/mean/max = -1.01/-0.62/-0.20, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.25/+1.68, target min/mean/max = +0.37/+1.25/+1.67, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.07
- abd: actual min/mean/max = -0.28/-0.13/+0.38, target min/mean/max = -0.21/-0.14/-0.07, mean |tracking error| = 0.03 rad, torque-saturated 1% of the time
- hip: actual min/mean/max = -0.91/-0.52/+0.00, target min/mean/max = -0.93/-0.51/-0.01, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.50, target min/mean/max = +0.36/+1.03/+1.51, mean |tracking error| = 0.04 rad, torque-saturated 1% of the time
- controller errors: none
