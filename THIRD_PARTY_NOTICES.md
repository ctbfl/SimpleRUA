# Third-party notices

## OrganizeIt

The SAPIEN scene setup and object loading in `src/simple_rua_envs` adapt the [OrganizeIt simulator](https://github.com/ru-arcl/OrganizeIt/tree/f963d958b92ce23f636585618916257aca696efb/src/organize_it/sim), including its RoboTwin-derived table and scene helpers. The OrganizeIt code license is reproduced below. The RoboTwin MIT notice is in `assets/ORGANIZEIT_NOTICES.md`.

The layouts for oi_0636 and oi_0777 are from the [OrganizeIt Dataset](https://huggingface.co/datasets/JunshanHuang/OrganizeIt-Dataset) by the OrganizeIt authors, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See `assets/ORGANIZEIT_LICENSE` for attribution and scope. The two original layout pairs are preserved. SimpleRUA adds a robot, its own camera and task protocol. Visual meshes are simplified and textures resized and re-encoded. Physics records are reduced to the fields used by the loader. Object collision files are unchanged.

The object credits, license scope, original links and attribution text are in `assets/asset_licenses.csv`. Table sources are in `assets/table_textures.csv`. The three RoboTwin records marked `release` identify the publisher’s terms for the collection. Individual model rights should be reviewed before public distribution.

## Robot assets

The robot description and meshes in `assets/panda` come from the Panda v3 bundle in [ManiSkill](https://github.com/mani-skill/ManiSkill) 3.0.0b20. The package's [Apache 2.0 license](https://github.com/mani-skill/ManiSkill/blob/main/LICENSE) is included in `assets/MANISKILL_LICENSE`. SimpleRUA simplifies the display meshes, keeps the original collision files and uses a custom 140 mm hand built in memory. Review the underlying Franka and RealSense mesh terms separately before redistribution. No rights in third-party assets are granted by SimpleRUA.

## OrganizeIt code license

MIT License

Copyright (c) 2026 The OrganizeIt Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Coding agent logos

The README identifies compatible CLIs using Codex, Claude Code, Qwen and Antigravity icons from [Lobe Icons](https://github.com/lobehub/lobe-icons) (`@lobehub/icons-static-svg` 1.107.0), the [DeepSeek Harness web app icon](https://github.com/deepseek-ai/deepseek-harness/tree/master/apps/web/public) (`@deepseek-ai/dsh-web-frontend` 0.3.0-rc.3) and the light and dark marks from [OpenCode](https://opencode.ai/brand). The names and marks belong to their respective owners. Compatibility does not imply endorsement.

### Lobe Icons and DeepSeek Harness

MIT License

Copyright (c) 2023 LobeHub

Copyright (c) 2026 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
