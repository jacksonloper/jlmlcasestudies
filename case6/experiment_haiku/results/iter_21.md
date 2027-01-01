# Iteration 21 results

**SCORE (torso forward +x displacement after 10s, on the hill): +4.474 m**

- HILL: the ground under the torso at the end is +0.399 m above the starting pad.
- final torso position: x=+4.474 y=-0.062 z=0.927 (started at x=0, y=0, z=0.56)
- final torso roll=+0.09 pitch=-0.01 yaw=+0.29 rad; upside down: False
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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.01  +0.01  0.53  +0.01  -0.00  +0.00  +0.08   +0.00     0.53
 1.0  +0.05  +0.00  0.51  +0.03  -0.01  +0.02  +0.31   +0.00     0.51
 1.5  +0.18  +0.02  0.50  -0.01  -0.02  +0.09  +0.43   +0.00     0.50
 2.0  +0.44  +0.05  0.50  +0.04  +0.02  +0.19  +0.62   +0.00     0.50
 2.5  +0.68  +0.11  0.51  -0.00  -0.05  +0.18  +0.76   +0.01     0.50
 3.0  +0.97  +0.24  0.52  -0.14  -0.15  +0.12  +0.62   +0.04     0.48
 3.5  +1.30  +0.30  0.57  +0.01  -0.05  +0.21  +0.65   +0.08     0.50
 4.0  +1.52  +0.34  0.60  -0.02  -0.12  +0.18  +0.76   +0.12     0.48
 4.5  +1.97  +0.37  0.63  +0.10  -0.02  +0.09  +0.96   +0.14     0.48
 5.0  +2.25  +0.37  0.66  +0.06  -0.06  +0.02  +0.86   +0.16     0.50
 5.5  +2.56  +0.39  0.70  -0.02  -0.09  -0.04  +0.92   +0.22     0.48
 6.0  +2.94  +0.43  0.74  -0.08  -0.11  +0.01  +0.65   +0.24     0.50
 6.5  +3.31  +0.38  0.78  +0.11  -0.03  +0.05  +0.82   +0.28     0.50
 7.0  +3.54  +0.33  0.80  +0.11  -0.04  +0.06  +0.79   +0.31     0.49
 7.5  +3.82  +0.31  0.82  +0.07  -0.03  -0.06  +0.91   +0.34     0.49
 8.0  +4.13  +0.33  0.87  -0.07  -0.10  -0.12  +0.85   +0.36     0.51
 8.5  +4.41  +0.33  0.89  -0.07  -0.08  +0.04  +0.23   +0.39     0.50
 9.0  +4.56  +0.22  0.90  +0.14  -0.01  +0.16  +0.48   +0.39     0.51
 9.5  +4.57  +0.07  0.91  +0.23  -0.02  +0.29  +0.10   +0.39     0.53
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .#.###..##..###..###...##...##..###....#...##...##...##...##...##....#....#...##.####....#..........
FR: .########.###..###..###..###...#...###...#...###..###..###...#...###..###..###...#...##...###..###..
BL: .#######.####..###..###..###..###...##..###..###..###..###..###...##...##...##..##...###...#....#...
BR: .####...##...##...##...##...##...##...##...##...##...##...##...##...##...##..###...##..#.#.##...##..
```

## Per-limb statistics
### FL
- foot contact duty: 0.42
- abd: actual min/mean/max = -0.13/-0.01/+0.06, target min/mean/max = -0.08/-0.01/+0.04, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.87/-0.49/+0.00, target min/mean/max = -0.86/-0.50/-0.14, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.01/+1.58, target min/mean/max = +0.27/+0.99/+1.59, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.49
- abd: actual min/mean/max = -0.13/-0.04/+0.11, target min/mean/max = -0.06/-0.05/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.84/-0.46/+0.00, target min/mean/max = -0.84/-0.47/-0.06, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.97/+1.54, target min/mean/max = +0.13/+0.94/+1.53, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.48
- abd: actual min/mean/max = -0.07/+0.05/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.96/-0.50/+0.00, target min/mean/max = -0.92/-0.47/-0.10, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.03/+1.73, target min/mean/max = +0.28/+1.02/+1.72, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.49
- abd: actual min/mean/max = -0.18/-0.07/+0.05, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.83/-0.47/+0.00, target min/mean/max = -0.82/-0.46/-0.02, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.93/+1.53, target min/mean/max = +0.04/+0.91/+1.52, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
