# Iteration 28 results

**SCORE (torso forward +x displacement after 10s, on the hill): +2.053 m**

- HILL: the ground under the torso at the end is +0.151 m above the starting pad.
- final torso position: x=+2.053 y=-0.815 z=0.720 (started at x=0, y=0, z=0.56)
- final torso roll=+0.28 pitch=+0.25 yaw=-0.73 rad; upside down: False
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
- iter 24: +5.133 m
- iter 25: +6.745 m
- iter 26: +6.662 m
- iter 27: +6.934 m
- iter 28: +2.053 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx  ground  z-ground
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00   +0.00     0.56
 0.5  +0.02  +0.01  0.53  -0.01  +0.02  +0.01  +0.10   +0.00     0.53
 1.0  +0.20  -0.01  0.52  +0.08  -0.01  +0.11  +0.84   +0.00     0.52
 1.5  +0.63  -0.08  0.50  +0.23  +0.05  +0.04  +0.77   +0.00     0.50
 2.0  +0.99  -0.25  0.53  +0.30  +0.09  -0.02  +0.52   +0.04     0.49
 2.5  +0.96  -0.52  0.59  +0.08  -0.04  +0.30  -0.35   +0.05     0.54
 3.0  +1.02  -0.77  0.52  +0.27  -0.27  +0.58  +0.07   +0.05     0.47
 3.5  +1.12  -0.88  0.60  +0.03  +0.01  +0.64  +0.30   +0.06     0.54
 4.0  +1.25  -0.82  0.66  -0.19  -0.06  +0.60  +0.09   +0.07     0.59
 4.5  +1.32  -0.58  0.58  -0.26  -0.05  +0.30  +0.13   +0.09     0.49
 5.0  +1.43  -0.39  0.59  -0.11  -0.06  +0.20  +0.50   +0.10     0.48
 5.5  +1.71  -0.31  0.66  -0.02  -0.07  +0.13  +0.65   +0.11     0.55
 6.0  +2.03  -0.37  0.72  +0.05  +0.12  +0.16  +0.69   +0.17     0.55
 6.5  +2.24  -0.46  0.71  +0.03  +0.04  +0.20  +0.35   +0.18     0.53
 7.0  +2.48  -0.36  0.69  -0.02  +0.04  +0.21  +0.48   +0.19     0.49
 7.5  +2.52  -0.16  0.71  -0.18  -0.11  -0.11  -0.28   +0.19     0.53
 8.0  +2.42  +0.04  0.70  -0.35  -0.26  -0.52  +0.06   +0.19     0.51
 8.5  +2.40  +0.18  0.67  -0.18  -0.07  -1.04  -0.08   +0.20     0.48
 9.0  +2.38  +0.03  0.69  +0.08  -0.04  -1.19  -0.14   +0.19     0.50
 9.5  +2.30  -0.40  0.72  +0.13  -0.00  -1.05  -0.09   +0.18     0.54
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ..##..##...#.......#.......#...#...#......##.###..##..##.......#..#..###.###..#...#..#.#.......#....
FR: .##.##..##..##..##..##..#...##..##..##.......#...#......##..##...#...................#...#..##..##..
BL: .#####..##...#...#...#...................#...#..##...#...#..................##..#....#..##...#......
BR: ..##..##..##..##..#...#...#...#...#...#...................#...#...#...#...#.......#...........#...#.
```

## Per-limb statistics
### FL
- foot contact duty: 0.32
- abd: actual min/mean/max = -0.14/-0.01/+0.11, target min/mean/max = -0.12/-0.00/+0.11, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.02/-0.46/+0.15, target min/mean/max = -0.97/-0.46/+0.11, mean |tracking error| = 0.12 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.94/+1.83, target min/mean/max = +0.04/+0.92/+1.85, mean |tracking error| = 0.16 rad, torque-saturated 2% of the time
- controller errors: none
### FR
- foot contact duty: 0.35
- abd: actual min/mean/max = -0.17/-0.04/+0.14, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.00/-0.51/+0.00, target min/mean/max = -0.94/-0.52/-0.06, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.05/+1.75, target min/mean/max = +0.13/+1.03/+1.73, mean |tracking error| = 0.15 rad, torque-saturated 1% of the time
- controller errors: none
### BL
- foot contact duty: 0.30
- abd: actual min/mean/max = -0.26/+0.04/+0.19, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -1.10/-0.51/+0.00, target min/mean/max = -1.04/-0.47/+0.10, mean |tracking error| = 0.14 rad, torque-saturated 2% of the time
- knee: actual min/mean/max = +0.00/+1.04/+1.92, target min/mean/max = +0.28/+1.04/+1.87, mean |tracking error| = 0.14 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.23
- abd: actual min/mean/max = -0.21/-0.07/+0.17, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.98/-0.39/+0.21, target min/mean/max = -0.96/-0.36/+0.12, mean |tracking error| = 0.16 rad, torque-saturated 5% of the time
- knee: actual min/mean/max = -0.02/+0.78/+1.83, target min/mean/max = +0.04/+0.72/+1.80, mean |tracking error| = 0.27 rad, torque-saturated 12% of the time
- controller errors: none
