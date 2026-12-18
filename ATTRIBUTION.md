# Third-party assets

The code, the leg policy (`results/a2_policy/policy_a2_ft2.onnx`) and the generated USD wrappers are covered by
the repository's MIT license. The files below keep their original licenses.

## Robot descriptions

| Path | Source | License |
|---|---|---|
| `assets/robots/a2_description/` (A2 URDF, meshes) | [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros), commit in `SOURCE_COMMIT` | BSD-3-Clause, see its `LICENSE` |
| `assets/robots/airbot_play_description/` (AIRBOT Play + G2) | [discoverse-dev/DISCOVERSE](https://github.com/discoverse-dev/DISCOVERSE), commit in `SOURCE_COMMIT` | MIT, see its `LICENSE` |

`a2_airbot.urdf` and `a2_piper.urdf` mount an arm on the A2 back plate. `a2_piper.urdf` expects AgileX's
`piper_description` ([agilexrobotics/piper_ros](https://github.com/agilexrobotics/piper_ros), MIT) next to
`a2_description`; it is not shipped here.

## Training code and A2 MJCF (`training/a2_supermimic/`)

| Part | Source | License |
|---|---|---|
| SuperMimic learner (buffer, state bridge, terrain, train loop; adapted) | [Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic) | MIT, `LICENSE_go2_supermimic` |
| `robot/a2*.xml` (A2 MJCF, actuators) | Unitree's `unitree_rl_mjlab` | Apache-2.0, `robot/LICENSE_unitree_rl_mjlab` |

## Object meshes (`assets/meshes/`, `assets/usd/`)

All from Sketchfab via Objaverse, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes: rescaled to real object sizes, re-oriented Z-up, some recoloured, converted to USD with convex-hull
collision and a mass (`assets/meshes/manifest.json`).

| Item | Model | Author |
|---|---|---|
| milk_tea_cup | [Paper Coffee Cup](https://sketchfab.com/3d-models/6b3afe782b204dfba87a03ddaf222958) | jashmcirwin |
| watermelon_rind | [Cut Watermelon](https://sketchfab.com/3d-models/948a560ee9ba4f19a8b1265affb6861a) | HanSoloSnipe |
| food_container | [Compostable Burger Box](https://sketchfab.com/3d-models/3b0493f7f22540c0844d01b3e10061ff) | spogna |
| red_paper_bag, purple_paper_bag | [Renova Shopping Bag](https://sketchfab.com/3d-models/4711c516a9d04f0c8892752ad82b1f12) | bahasukkar |
| red_solo_cup | [Solo Cup](https://sketchfab.com/3d-models/22798b1b718749608a0e729d576727a4) | idyllKingdom |
| travel_cup | [Travel Coffee Cup](https://sketchfab.com/3d-models/d53a41cb68c7420aaaa05f44ca0197b6) | oliver.tommy |
| milk_carton | [BudmanFlorencia_C3_leche_leky](https://sketchfab.com/3d-models/f0bd42a4435e456a842cdb86a393ff1f) | florbu |
