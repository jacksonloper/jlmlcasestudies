# Iteration 13 results

**SCORE (torso +x when the pole fell, or at 10s if it never fell): +7.164 m**

- POLE: stayed up for the whole run. Largest lean 0.16 rad (it falls at 0.20).
- final torso position: x=+7.164 y=-1.655 z=0.485 (started at x=0, y=0, z=0.56)
- final torso roll=+0.02 pitch=+0.00 yaw=-0.22 rad; upside down: False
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
- iter 12: +8.119 m
- iter 13: +7.164 m

## Torso trajectory (every 0.5 s)
```
   t      x      y     z   roll  pitch    yaw     vx
 0.0  +0.00  +0.00  0.56  +0.00  +0.00  +0.00  +0.00
 0.5  +0.00  +0.00  0.53  -0.00  -0.00  +0.00  +0.03
 1.0  +0.02  +0.01  0.52  +0.00  -0.01  -0.02  +0.10
 1.5  +0.10  +0.00  0.51  +0.01  -0.02  +0.02  +0.34
 2.0  +0.27  +0.00  0.50  +0.03  -0.00  +0.09  +0.43
 2.5  +0.49  +0.01  0.49  +0.04  -0.00  +0.01  +0.57
 3.0  +0.78  -0.00  0.49  +0.03  -0.01  -0.12  +0.71
 3.5  +1.15  -0.08  0.49  +0.06  +0.02  -0.24  +0.90
 4.0  +1.53  -0.22  0.49  +0.07  +0.03  -0.34  +1.02
 4.5  +1.94  -0.36  0.49  +0.01  +0.00  -0.36  +1.10
 5.0  +2.42  -0.50  0.49  -0.06  -0.03  -0.34  +1.01
 5.5  +2.88  -0.64  0.49  -0.02  +0.00  -0.22  +0.94
 6.0  +3.34  -0.77  0.49  +0.04  +0.02  -0.26  +1.15
 6.5  +3.80  -0.88  0.49  -0.02  -0.01  -0.30  +1.08
 7.0  +4.28  -1.00  0.49  -0.05  -0.02  -0.25  +0.98
 7.5  +4.76  -1.11  0.49  +0.00  -0.00  -0.19  +1.09
 8.0  +5.23  -1.22  0.49  +0.02  +0.01  -0.24  +1.10
 8.5  +5.71  -1.32  0.49  -0.01  -0.01  -0.27  +1.08
 9.0  +6.19  -1.44  0.49  -0.04  -0.02  -0.25  +1.04
 9.5  +6.68  -1.55  0.48  -0.01  -0.01  -0.20  +1.06
```

## Pole lean from vertical (every 0.1 s for the first 3 s, then every 0.5 s; rad; falls at 0.20 total)
```
   t  forward    left   total
 0.0   +0.00   +0.00    0.00
 0.1   +0.01   -0.01    0.01
 0.2   -0.01   -0.01    0.01
 0.3   -0.01   +0.01    0.02
 0.4   -0.01   +0.04    0.04
 0.5   -0.01   +0.04    0.04
 0.6   -0.01   +0.02    0.02
 0.7   -0.01   -0.01    0.01
 0.8   -0.02   -0.05    0.06
 0.9   -0.02   -0.08    0.08
 1.0   -0.03   -0.05    0.06
 1.1   -0.03   +0.01    0.04
 1.2   -0.02   +0.04    0.05
 1.3   -0.04   +0.01    0.04
 1.4   -0.04   -0.04    0.06
 1.5   -0.07   -0.08    0.10
 1.6   -0.08   -0.07    0.10
 1.7   -0.05   -0.03    0.06
 1.8   -0.05   +0.01    0.05
 1.9   +0.00   +0.01    0.01
 2.0   +0.01   -0.03    0.03
 2.1   +0.01   -0.07    0.07
 2.2   -0.04   -0.07    0.08
 2.3   -0.10   -0.10    0.15
 2.4   -0.04   -0.10    0.11
 2.5   -0.00   -0.10    0.10
 2.6   +0.01   -0.08    0.08
 2.7   -0.04   -0.02    0.04
 2.8   -0.14   -0.02    0.14
 2.9   -0.06   -0.02    0.06
 3.0   -0.00   -0.07    0.07
 3.5   -0.02   -0.09    0.09
 4.0   -0.04   -0.11    0.12
 4.5   -0.06   -0.03    0.07
 5.0   +0.01   +0.06    0.06
 5.5   +0.04   +0.03    0.05
 6.0   -0.06   -0.08    0.10
 6.5   -0.03   -0.01    0.03
 7.0   +0.02   +0.06    0.07
 7.5   -0.04   -0.02    0.04
 8.0   -0.02   -0.07    0.07
 8.5   -0.03   -0.00    0.03
 9.0   -0.01   +0.04    0.04
 9.5   -0.02   +0.00    0.02
```

## Foot contact diagram (one char per 0.1 s; # = foot on ground most of that window, . = in air)
```
t:  0         1         2         3         4         5         6         7         8         9         
FL: .#####..###..###.####..##...##...##...##...##...##..###...##...##...##...##...##...##...##...##...##
FR: .########.###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BL: .#######.####..###...##...##..###..###..###..###..###..###..###..###..###..###..###..###..###..###..
BR: .#####.###..###...###.###..###..###..###...##...##...##...##...##...##...##..###...##...##...##...##
```

## Per-limb statistics
### FL
- foot contact duty: 0.54
- abd: actual min/mean/max = -0.06/-0.00/+0.07, target min/mean/max = -0.04/-0.00/+0.02, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.76/-0.43/+0.00, target min/mean/max = -0.76/-0.42/-0.14, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.86/+1.33, target min/mean/max = +0.27/+0.84/+1.34, mean |tracking error| = 0.06 rad, torque-saturated 0% of the time
- controller errors: none
### FR
- foot contact duty: 0.53
- abd: actual min/mean/max = -0.12/-0.06/+0.02, target min/mean/max = -0.06/-0.05/-0.00, mean |tracking error| = 0.01 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.89/-0.46/+0.00, target min/mean/max = -0.87/-0.45/-0.06, mean |tracking error| = 0.09 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.90/+1.53, target min/mean/max = +0.13/+0.90/+1.53, mean |tracking error| = 0.08 rad, torque-saturated 0% of the time
- controller errors: none
### BL
- foot contact duty: 0.54
- abd: actual min/mean/max = +0.00/+0.06/+0.11, target min/mean/max = +0.06/+0.06/+0.06, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.76/-0.43/+0.00, target min/mean/max = -0.73/-0.43/-0.10, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.96/+1.38, target min/mean/max = +0.28/+0.94/+1.38, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
### BR
- foot contact duty: 0.60
- abd: actual min/mean/max = -0.15/-0.08/+0.00, target min/mean/max = -0.08/-0.08/-0.08, mean |tracking error| = 0.02 rad, torque-saturated 0% of the time
- hip: actual min/mean/max = -0.75/-0.42/+0.00, target min/mean/max = -0.74/-0.43/-0.02, mean |tracking error| = 0.05 rad, torque-saturated 0% of the time
- knee: actual min/mean/max = +0.00/+0.88/+1.32, target min/mean/max = +0.04/+0.86/+1.33, mean |tracking error| = 0.07 rad, torque-saturated 0% of the time
- controller errors: none
