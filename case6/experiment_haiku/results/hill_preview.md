# Hill preview: the four round-20 controllers, unchanged, run on the hill (not a scored round)

**SCORE (torso forward +x displacement after 10s, on the hill): +2.968 m**

- HILL: the ground under the torso at the end is +0.257 m above the starting pad.
- final torso position: x=+2.968 y=+0.923 z=0.744 (started at x=0, y=0, z=0.56)
- final torso roll=-0.21 pitch=-0.09 yaw=+0.58 rad; upside down: False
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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.00  +0.00  0.53  -0.00  -0.00  +0.00  +0.02   +0.00     0.53
 1.0  +0.01  +0.01  0.52  +0.01  -0.01  -0.01  +0.05   +0.00     0.52
 1.5  +0.06  -0.00  0.51  +0.01  -0.02  -0.01  +0.25   +0.00     0.51
 2.0  +0.16  -0.02  0.50  +0.03  -0.00  +0.07  +0.28   +0.00     0.50
 2.5  +0.31  -0.01  0.50  +0.04  +0.00  +0.06  +0.41   +0.00     0.50
 3.0  +0.49  +0.01  0.50  +0.02  -0.02  +0.03  +0.42   +0.00     0.50
 3.5  +0.67  +0.04  0.51  -0.02  -0.07  +0.06  +0.54   +0.01     0.50
 4.0  +0.92  +0.09  0.52  -0.06  -0.11  +0.10  +0.51   +0.04     0.48
 4.5  +1.15  +0.11  0.56  +0.00  -0.06  +0.21  +0.42   +0.07     0.48
 5.0  +1.32  +0.15  0.58  -0.03  -0.11  +0.20  +0.57   +0.07     0.51
 5.5  +1.53  +0.27  0.59  -0.12  -0.15  +0.22  +0.26   +0.11     0.48
 6.0  +1.76  +0.30  0.62  +0.05  -0.07  +0.31  +0.67   +0.15     0.47
 6.5  +1.95  +0.40  0.64  -0.06  -0.09  +0.22  +0.48   +0.14     0.50
 7.0  +2.14  +0.49  0.65  -0.11  -0.10  +0.28  +0.19   +0.17     0.48
 7.5  +2.36  +0.53  0.68  -0.03  -0.09  +0.28  +0.65   +0.18     0.50
 8.0  +2.56  +0.71  0.69  -0.14  -0.11  +0.27  +0.32   +0.21     0.48
 8.5  +2.64  +0.70  0.72  -0.14  -0.06  +0.36  +0.09   +0.22     0.50
 9.0  +2.80  +0.71  0.74  +0.02  +0.01  +0.46  +0.42   +0.23     0.51
 9.5  +2.86  +0.81  0.74  -0.13  -0.13  +0.39  +0.24   +0.23     0.52
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .#####..###..###.####..##...##...##...##..###...##..####..##...##..###...##...########.###...##.####
FR: .########.###..###..###..###..###..###...#...###..##....##..###..##...###..###...#....#...###...#...
BL: .############..###...##...##..###..###..###...##..###..###..###..###..###..###.####..###...#...###..
BR: .#####.###..###...###.###..###...##...##...##..###...##...##..###...##...##...##...##...##..###....#
```

## Per-limb statistics
### FL
- foot contact duty: 0.64
- abd: actual min/mean/max = -0.11/-0.01/+0.10, target min/mean/max = -0.02/+0.01/+0.06, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.68/-0.40/+0.00, target min/mean/max = -0.69/-0.43/-0.14, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.89/+1.27, target min/mean/max = +0.27/+0.85/+1.27, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.51
- abd: actual min/mean/max = -0.13/-0.05/+0.02, target min/mean/max = -0.06/-0.05/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.68/-0.42/+0.00, target min/mean/max = -0.67/-0.42/-0.06, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.86/+1.25, target min/mean/max = +0.13/+0.85/+1.25, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.56
- abd: actual min/mean/max = -0.05/+0.05/+0.10, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.69/-0.44/+0.00, target min/mean/max = -0.66/-0.42/-0.10, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.94/+1.30, target min/mean/max = +0.28/+0.93/+1.28, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.54
- abd: actual min/mean/max = -0.12/-0.07/+0.02, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.66/-0.42/+0.00, target min/mean/max = -0.64/-0.41/-0.02, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.82/+1.21, target min/mean/max = +0.04/+0.81/+1.21, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- controller errors: none
