# Iteration 11 results

**SCORE (torso +x when the pole fell, or at 10s if it never fell): +7.712 m**

- POLE: stayed up for the whole run. Largest lean 0.24 rad (it falls at 0.38).
- final torso position: x=+7.712 y=-1.344 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=-0.01 pitch=-0.01 yaw=-0.24 rad; upside down: False
- fraction of time torso (belly/back) was touching the ground: 0.00

## Score history (all iterations so far) -- iterations 1-10 had no pole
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

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.00  -0.03  0.51  +0.05  -0.01  -0.01  +0.13
 1.0  +0.02  +0.01  0.51  -0.01  -0.04  -0.01  +0.15
 1.5  +0.11  -0.02  0.50  +0.07  +0.01  +0.06  +0.32
 2.0  +0.26  +0.01  0.50  -0.05  -0.05  -0.06  +0.45
 2.5  +0.59  -0.00  0.49  +0.00  +0.01  -0.00  +0.79
 3.0  +0.99  -0.05  0.49  +0.07  +0.03  -0.11  +1.06
 3.5  +1.41  -0.10  0.49  +0.04  +0.01  -0.17  +1.09
 4.0  +1.88  -0.16  0.49  -0.02  -0.02  -0.20  +1.07
 4.5  +2.37  -0.24  0.48  -0.04  -0.02  -0.15  +1.02
 5.0  +2.86  -0.32  0.48  +0.01  +0.00  -0.14  +1.11
 5.5  +3.33  -0.40  0.49  +0.01  -0.00  -0.20  +1.08
 6.0  +3.80  -0.49  0.49  -0.01  -0.01  -0.23  +1.08
 6.5  +4.29  -0.59  0.49  -0.03  -0.02  -0.22  +1.06
 7.0  +4.79  -0.69  0.48  -0.01  -0.01  -0.21  +1.08
 7.5  +5.27  -0.80  0.49  +0.00  -0.00  -0.23  +1.10
 8.0  +5.76  -0.90  0.49  -0.01  -0.01  -0.25  +1.09
 8.5  +6.24  -1.02  0.49  -0.02  -0.02  -0.24  +1.06
 9.0  +6.74  -1.13  0.48  -0.01  -0.01  -0.23  +1.08
 9.5  +7.22  -1.24  0.49  -0.01  -0.01  -0.23  +1.09
```

## Pole lean from vertical (every 0.1 s for the first 3 s, then every 0.5 s; rad; falls at 0.38 total)
```
   t  forward    left   total
 0.0   +0.00   +0.00    0.00
 0.1   +0.02   -0.00    0.02
 0.2   -0.01   +0.00    0.01
 0.3   -0.04   -0.03    0.05
 0.4   -0.07   -0.07    0.10
 0.5   -0.08   -0.14    0.16
 0.6   -0.06   -0.17    0.18
 0.7   -0.03   -0.17    0.17
 0.8   -0.01   -0.15    0.15
 0.9   +0.01   -0.11    0.11
 1.0   -0.04   -0.06    0.07
 1.1   -0.10   +0.02    0.10
 1.2   -0.12   +0.07    0.14
 1.3   -0.11   +0.05    0.12
 1.4   -0.00   -0.00    0.00
 1.5   +0.05   -0.10    0.11
 1.6   +0.03   -0.17    0.18
 1.7   -0.02   -0.19    0.19
 1.8   -0.11   -0.14    0.18
 1.9   -0.07   -0.05    0.09
 2.0   -0.06   +0.00    0.06
 2.1   -0.10   +0.10    0.14
 2.2   -0.11   +0.16    0.19
 2.3   -0.13   +0.20    0.24
 2.4   -0.04   +0.14    0.15
 2.5   +0.02   +0.02    0.03
 2.6   +0.07   -0.07    0.10
 2.7   +0.01   -0.07    0.07
 2.8   -0.13   -0.10    0.16
 2.9   -0.07   -0.09    0.11
 3.0   -0.02   -0.14    0.14
 3.5   -0.04   -0.07    0.08
 4.0   -0.02   +0.00    0.02
 4.5   -0.00   +0.04    0.04
 5.0   -0.03   -0.04    0.05
 5.5   -0.02   -0.05    0.06
 6.0   -0.03   -0.01    0.03
 6.5   -0.02   +0.01    0.02
 7.0   -0.02   -0.00    0.02
 7.5   -0.03   -0.04    0.04
 8.0   -0.03   -0.01    0.03
 8.5   -0.02   +0.01    0.02
 9.0   -0.02   -0.00    0.02
 9.5   -0.03   -0.02    0.03
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: ....#..########...##..###...##...##...##...##...##...##...##...##...##...##...##...##...##...##...##
FR: .#######...##..###...#...###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .#######..###...##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: ...###.####.####.###...##..###..###...##...##...##..###...##...##...##...##...##...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.51
- abd: actual min/mean/max = -0.05/-0.00/+0.07, target min/mean/max = -0.03/-0.00/+0.02, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.76/-0.44/+0.00, target min/mean/max = -0.75/-0.44/-0.13, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.90/+1.34, target min/mean/max = +0.27/+0.88/+1.34, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.51
- abd: actual min/mean/max = -0.11/-0.06/+0.02, target min/mean/max = -0.06/-0.06/-0.00, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.49/+0.00, target min/mean/max = -0.87/-0.48/-0.06, mean |tracking error| = 0.10 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.96/+1.53, target min/mean/max = +0.13/+0.95/+1.53, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.52
- abd: actual min/mean/max = +0.00/+0.06/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.76/-0.45/+0.00, target min/mean/max = -0.73/-0.45/-0.10, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+1.02/+1.38, target min/mean/max = +0.28/+0.99/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.59
- abd: actual min/mean/max = -0.13/-0.08/+0.01, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.73/-0.45/+0.00, target min/mean/max = -0.73/-0.46/-0.17, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.95/+1.31, target min/mean/max = +0.67/+0.92/+1.32, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
