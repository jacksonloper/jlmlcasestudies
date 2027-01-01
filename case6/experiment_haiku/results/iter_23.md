# Iteration 23 results

**SCORE (torso forward +x displacement after 10s, on the hill): +6.205 m**

- HILL: the ground under the torso at the end is +0.588 m above the starting pad.
- final torso position: x=+6.205 y=+0.057 z=1.072 (started at x=0, y=0, z=0.56)
- final torso roll=-0.34 pitch=-0.30 yaw=-0.14 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far) -- iterations 1-10 flat ground, 11-13 a pole, 14-20 a ball in a dish, 21 on the hill
- iter 1: -0.138 m
- iter 2: +7.849 m
- iter 3: -0.552 m
- iter 4: +7.435 m
- iter 5: +8.044 m
- iter 6: +8.345 m
- iter 7: +7.869 m
- iter 8: +8.345 m
- iter 9: +8.345 m
- iter 10: +8.345 m
- iter 11: +7.712 m
- iter 12: +8.119 m
- iter 13: +7.164 m
- iter 14: +0.069 m
- iter 15: +4.335 m
- iter 16: +4.335 m
- iter 17: +4.335 m
- iter 18: +4.335 m
- iter 19: +4.742 m
- iter 20: +5.021 m
- iter 21: +4.474 m
- iter 22: +6.334 m
- iter 23: +6.205 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.03  +0.02  0.52  +0.01  -0.00  -0.03  +0.20   +0.00     0.52
 1.0  +0.20  -0.01  0.50  +0.07  +0.02  +0.08  +0.80   +0.00     0.50
 1.5  +0.63  -0.06  0.50  +0.16  +0.04  +0.02  +1.13   +0.00     0.50
 2.0  +0.94  -0.09  0.53  +0.10  -0.05  -0.06  +1.01   +0.04     0.49
 2.5  +1.28  -0.10  0.58  +0.01  -0.10  -0.07  +0.99   +0.07     0.50
 3.0  +1.72  -0.14  0.62  +0.05  -0.06  -0.05  +0.92   +0.12     0.50
 3.5  +2.11  -0.23  0.65  +0.15  -0.02  -0.04  +1.14   +0.17     0.48
 4.0  +2.45  -0.30  0.70  +0.09  -0.03  -0.11  +0.94   +0.18     0.51
 4.5  +2.78  -0.37  0.74  +0.06  -0.06  -0.12  +1.02   +0.24     0.49
 5.0  +3.17  -0.38  0.77  -0.06  -0.13  -0.08  +0.95   +0.28     0.48
 5.5  +3.60  -0.38  0.81  -0.02  -0.10  +0.04  +0.86   +0.29     0.51
 6.0  +4.01  -0.40  0.84  +0.08  -0.04  -0.03  +1.17   +0.36     0.48
 6.5  +4.40  -0.40  0.89  -0.01  -0.11  -0.02  +0.91   +0.38     0.50
 7.0  +4.80  -0.39  0.92  +0.03  -0.09  +0.01  +1.03   +0.42     0.51
 7.5  +5.18  -0.36  0.96  -0.06  -0.11  -0.04  +1.00   +0.49     0.48
 8.0  +5.57  -0.34  1.02  -0.06  -0.10  +0.03  +0.62   +0.51     0.51
 8.5  +5.88  -0.30  1.04  -0.08  -0.15  +0.03  +0.88   +0.55     0.49
 9.0  +6.24  -0.17  1.07  -0.23  -0.23  +0.04  +0.42   +0.57     0.49
 9.5  +6.28  -0.03  1.08  -0.33  -0.24  +0.20  -0.42   +0.59     0.49
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ...##...##...##...##...#....##...#....##...#....##...##...##...##...##...##..###...##...##.####..#.#
FR: .###.###..###..###..###...##..##...###..###..###..###..###..###..##...###...#....#....#....#........
BL: .##.####..###..###..###..###...##...#....##...##..###...##..###...##..###..###...##..##...#.#..###..
BR: ..###...##...##...##...##...##...##..###...##...##...##...##...##...##...##...##...##...##....#...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.44
- abd: actual min/mean/max = -0.19/-0.01/+0.14, target min/mean/max = -0.06/-0.00/+0.10, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.92/-0.48/+0.08, target min/mean/max = -0.92/-0.49/+0.02, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.99/+1.68, target min/mean/max = +0.28/+0.97/+1.68, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.40
- abd: actual min/mean/max = -0.13/-0.05/+0.09, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.93/-0.50/+0.00, target min/mean/max = -0.91/-0.50/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.02/+1.65, target min/mean/max = +0.13/+1.00/+1.64, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.47
- abd: actual min/mean/max = -0.21/+0.04/+0.13, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.95/-0.49/+0.04, target min/mean/max = -0.93/-0.46/+0.12, mean |tracking error| = 0.12 rad, torque-saturated 2% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.68, target min/mean/max = +0.28/+1.01/+1.67, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.51
- abd: actual min/mean/max = -0.14/-0.06/+0.04, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.90/-0.52/+0.00, target min/mean/max = -0.89/-0.49/-0.02, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.00/+1.63, target min/mean/max = +0.04/+0.99/+1.64, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
