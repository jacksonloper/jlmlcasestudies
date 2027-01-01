# Iteration 1 results

**SCORE (torso forward +x displacement after 10s): +0.840 m**

- final torso position: x=+0.840 y=+0.901 z=0.050 (started at x=0, y=0, z=0.56)
- final torso roll=+3.14 pitch=+0.00 yaw=+0.98 rad; upside down: True
- fraction of time torso (belly/back) was touching the ground: 0.43

## Score history (all iterations so far)
- iter 1: +0.840 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.06  +0.00  0.47  -0.03  -0.01  +0.04  +0.37
 1.0  +0.31  +0.12  0.46  -0.20  +0.12  +0.12  +0.44
 1.5  +0.42  +0.07  0.48  +0.08  -0.05  +0.37  +0.62
 2.0  +0.80  +0.10  0.45  -0.14  +0.20  +0.14  +0.57
 2.5  +0.90  +0.21  0.42  -0.20  +0.11  +0.51  +0.06
 3.0  +0.88  +0.23  0.46  -0.15  +0.05  +0.44  +0.34
 3.5  +1.10  +0.22  0.48  +0.08  -0.04  +0.45  +0.96
 4.0  +1.55  +0.41  0.45  -0.19  +0.25  +0.29  +0.55
 4.5  +1.67  +0.60  0.45  -0.38  +0.38  +0.77  -0.42
 5.0  +1.41  +0.61  0.43  -0.62  +0.17  +1.11  -0.61
 5.5  +0.93  +0.84  0.17  -2.08  +0.01  +0.96  -0.46
 6.0  +0.82  +0.91  0.09  +2.84  +0.00  +0.98  +0.04
 6.5  +0.84  +0.90  0.05  +3.14  +0.00  +0.98  +0.00
 7.0  +0.84  +0.90  0.05  +3.14  +0.00  +0.98  +0.00
 7.5  +0.84  +0.90  0.05  +3.14  +0.00  +0.98  +0.00
 8.0  +0.84  +0.90  0.05  +3.14  +0.00  +0.98  +0.00
 8.5  +0.84  +0.90  0.05  +3.14  +0.00  +0.98  +0.00
 9.0  +0.84  +0.90  0.05  +3.14  +0.00  +0.98  +0.00
 9.5  +0.84  +0.90  0.05  +3.14  +0.00  +0.98  +0.00
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .##....#.####.....#####.####.####....######.#########...............................................
FR: .##.#....#....#..#.#....#....#....#.##.#....#.......................................................
BL: .####..###...##...##....#....#...##...#.........##..##..............................................
BR: .##...##........##..............#...##..............................................................
```

## Per-limb statistics
### FL
- foot contact duty: 0.35
- abd: actual min/mean/max = -0.14/+0.03/+0.14, target min/mean/max = +0.00/+0.06/+0.06, mean |tracking error| = 0.03 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.79/-0.43/+0.08, target min/mean/max = -0.82/-0.48/-0.06, mean |tracking error| = 0.07 rad, torque-saturated 1% of the time
- knee: actual min/mean/max = +0.00/+1.02/+1.71, target min/mean/max = +0.13/+0.97/+1.47, mean |tracking error| = 0.10 rad, torque-saturated 4% of the time
- controller errors: none
### FR
- foot contact duty: 0.15
- abd: actual min/mean/max = -0.20/-0.08/+0.05, target min/mean/max = -0.08/-0.08/-0.00, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.82/-0.46/+0.00, target min/mean/max = -0.76/-0.47/-0.02, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.97/+1.60, target min/mean/max = +0.04/+0.94/+1.41, mean |tracking error| = 0.06 rad, torque-saturated 1% of the time
- controller errors: none
### BL
- foot contact duty: 0.20
- abd: actual min/mean/max = -0.10/+0.07/+0.15, target min/mean/max = +0.08/+0.08/+0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.96/-0.60/+0.00, target min/mean/max = -0.89/-0.58/-0.14, mean |tracking error| = 0.11 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.16/+1.55, target min/mean/max = +0.28/+1.16/+1.53, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.09
- abd: actual min/mean/max = -0.18/-0.07/+0.07, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.80/-0.53/+0.00, target min/mean/max = -0.78/-0.52/-0.30, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.05/+1.42, target min/mean/max = +0.93/+1.05/+1.41, mean |tracking error| = 0.04 rad, torque-saturated 0% of the time
- controller errors: none
