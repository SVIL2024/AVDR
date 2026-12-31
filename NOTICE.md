# Attribution

The detector implementation under vendor/lagovad is the LaGoVAD model subset from the research snapshot used for this project. The original project is [LaGoVAD-PreVAD](https://github.com/Kamino666/LaGoVAD-PreVAD). The upstream license is included at vendor/lagovad/LICENSE. This snapshot includes compatibility changes for local CLIP text loading, text encoder arguments and deferred visualization imports. Only the model files needed for inference are retained. The upstream data pipeline and visualization helpers are outside this distribution. The model files retain their original notices, including the RoFormer and VadCLIP acknowledgments.

AVDR uses CLIP (arXiv:2103.00020), LAION-CLAP (arXiv:2211.06687), LaGoVAD and PreVAD (arXiv:2503.13160). Please cite the original datasets and models as appropriate. Third-party licenses apply to their respective components. A separate license for the authors' original code has not been designated.
