# RoboGauge audit by policy and terrain

These are the original V3 [72 Single runs](../../results/cf/gauge_runs.csv), re-aggregated for this paper. The [12 full-precision rows](../../results/recovery/gauge.csv) average six upstream scores with equal weight per cell. Each combines levels 3 and 8 and three fixed (seed, added kg, friction) settings (0,0,1), (1,1,0.5) and (2,2,1.5). A level/physics cell has one paired trial. The base is the corresponding upstream gait. The filter is the V3 blind speed intervention. No V4 model was selected or evaluated here.

The evaluator uses the original target and normalized scores. Higher linear and angular tracking scores are better despite their upstream names ending in _err. See the [pinned implementation review](../cf/RESEARCH.md) and [official outputs by episode](../../results/cf/gauge/). Penetration warnings occurred four times per arm. No episodes were discarded. Neither pooling the two levels nor counting goals reproduces a full Stress score.

| Policy | Terrain | Method | success | quality_score | terrain_quality_score | lin_vel_err | ang_vel_err |
|---|---|---|---:|---:|---:|---:|---:|
| CTS | wave | base | 5/6 | 0.5897 | 0.5171 | 0.7074 | 0.4861 |
| CTS | wave | filter | 5/6 | 0.5866 | 0.5165 | 0.6806 | 0.4952 |
| CTS | stairs_fd | base | 5/6 | 0.4674 | 0.4938 | 0.5930 | 0.3221 |
| CTS | stairs_fd | filter | 5/6 | 0.4594 | 0.4923 | 0.5938 | 0.3146 |
| CTS | obstacle | base | 5/6 | 0.6140 | 0.5217 | 0.6854 | 0.4687 |
| CTS | obstacle | filter | 5/6 | 0.5835 | 0.5159 | 0.6912 | 0.4380 |
| MoE | wave | base | 5/6 | 0.6145 | 0.5218 | 0.6912 | 0.5321 |
| MoE | wave | filter | 5/6 | 0.6156 | 0.5220 | 0.6891 | 0.5317 |
| MoE | stairs_fd | base | 6/6 | 0.5635 | 0.5121 | 0.6416 | 0.4122 |
| MoE | stairs_fd | filter | 5/6 | 0.5562 | 0.5107 | 0.6335 | 0.4067 |
| MoE | obstacle | base | 6/6 | 0.6693 | 0.5322 | 0.7695 | 0.5259 |
| MoE | obstacle | filter | 6/6 | 0.6780 | 0.5338 | 0.7653 | 0.5205 |

| Policy | Terrain | Method | dof_limits | dof_power | friction_margin | orientation_stability | torque_smoothness | zmp_margin |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CTS | wave | base | 0.9304 | 0.8075 | 0.4919 | 0.9460 | 0.7633 | 0.8666 |
| CTS | wave | filter | 0.9296 | 0.8093 | 0.4984 | 0.9356 | 0.7672 | 0.8588 |
| CTS | stairs_fd | base | 0.8953 | 0.8017 | 0.6382 | 0.9014 | 0.7852 | 0.8857 |
| CTS | stairs_fd | filter | 0.8929 | 0.8029 | 0.6542 | 0.8753 | 0.7852 | 0.8699 |
| CTS | obstacle | base | 0.9218 | 0.8385 | 0.6724 | 0.9513 | 0.7973 | 0.8510 |
| CTS | obstacle | filter | 0.9203 | 0.8305 | 0.6782 | 0.9308 | 0.7867 | 0.8588 |
| MoE | wave | base | 0.9324 | 0.8012 | 0.5334 | 0.9513 | 0.7511 | 0.8813 |
| MoE | wave | filter | 0.9325 | 0.8044 | 0.5532 | 0.9515 | 0.7515 | 0.8753 |
| MoE | stairs_fd | base | 0.8937 | 0.7622 | 0.7189 | 0.9526 | 0.7504 | 0.8966 |
| MoE | stairs_fd | filter | 0.8921 | 0.7626 | 0.7170 | 0.9469 | 0.7524 | 0.8940 |
| MoE | obstacle | base | 0.9376 | 0.8478 | 0.7156 | 0.9531 | 0.7878 | 0.8772 |
| MoE | obstacle | filter | 0.9373 | 0.8504 | 0.7211 | 0.9528 | 0.7907 | 0.8717 |

CTS reached five goals per cell with or without the filter. Its largest quality decline occurred on obstacles (0.6140 to 0.5835), even though its linear score increased. MoE lost one stair goal and showed a small obstacle quality gain (0.6693 to 0.6780). Small cells and coupled randomization factors limit interpretation.
