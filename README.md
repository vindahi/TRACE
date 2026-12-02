# Unity of Knowledge and Action: Channeling Trust for Self-Evolution in Label-Free Medical VQA

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-red.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.9+-green.svg)](https://www.python.org/)

Official implementation of **TRACE** (Trust-aware Routing for Adaptive Complementary Self-Evolution) for Label-Free Online Medical Visual Question Answering (Med-VQA).

---

## 👥 Authors & Affiliations

**Ruifan Zuo**<sup>1</sup>, Guocheng Hu<sup>1</sup>, Jiang Li<sup>2</sup>, Xiang Lei<sup>3</sup>, Zhikun Hu<sup>1</sup>, Tian Gan<sup>1*</sup>

<sup>1</sup> School of Computer Technology and Sciences, Shandong University, Qingdao, China  
<sup>2</sup> Office of Cancer Screening, National Cancer Center / National Clinical Research Center for Cancer / Cancer Hospital, Chinese Academy of Medical Sciences and Peking Union Medical College, Beijing, China  
<sup>3</sup> Zhiyang Innovation Co., Ltd., Jinan, China.


---

## 💡 Key Insight

Label-free online Med-VQA requires models to learn from sequential streams using only self-generated predictions. However, **indiscriminate self-updating risks amplifying systematic errors**. 

Existing methods predetermine fixed evolution targets (e.g., always updating memory, or always updating parameters), ignoring a critical fact: **even an admissible sample may provide little useful learning signal for certain model states**. 

Our core insight is that **feedback admission and update allocation should be separate decisions**, rather than consequences of a fixed evolution target. Not every confident prediction should trigger a model update. Safe evolution requires evaluating:
1. Whether an experience is admissible.
2. Which state can benefit from it.
3. Whether symbolic and parametric updates are compatible.

---

## 🌟 Highlights

- 🎯 **Novel Formulation**: We formulate label-free online Med-VQA as a sample-wise update-allocation problem, separating endogenous reliability, channel-specific utility, and cross-channel compatibility.
- 🧠 **TRACE Framework**: A four-way post-predict router that dynamically directs each experience to **None**, **Symbolic**, **Parametric**, or **Dual** evolution under a strict *predict-then-evolve* protocol.
- 🛡️ **Trust-Aware Mechanism**: Estimates per-sample reliability proxies from endogenous consensus to compute routing signals, preventing unreliable feedback from corrupting the model state.
- 🚀 **State-of-the-Art Performance**: Extensive experiments on two Med-VQA datasets across three MLLM backbones show TRACE outperforms its non-evolving counterpart in all six settings by up to **7.1 percentage points**, and surpasses fixed routing policies on SLake-Open.

---

## 🏗️ Method Overview

![TRACE Overview](fig.png)

 Overview of TRACE vs. Standard Baselines. TRACE maintains a symbolic skill library and LoRA parameters, routing each experience to None, Symbolic, Parametric, or Dual evolution based on endogenous consensus and learning signals.*

---

## 📌 Main Contributions

1. **Problem Formulation**: We pioneer the formulation of label-free online Med-VQA as an update-allocation problem, addressing the critical challenge of uncontrolled model evolution in the medical domain.
2. **Technical Innovation**: We develop **TRACE**, a novel framework that coordinates symbolic skill evolution with signal-adaptive LoRA optimization, utilizing group-relative optimization and pseudo-label supervision adaptively.
3. **Comprehensive Evaluation**: We conduct extensive experiments holding the online stream, candidate budget, and decoding settings fixed across adaptation policies, demonstrating the robustness and superiority of our approach.

---

## 🚀 Quick Start


```bash
# Clone the repository
# Install dependencies
# Run training
```

---

## 📬 Contact

If you have any questions, suggestions, or would like to collaborate, please feel free to reach out:

- **Ruifan Zuo**  
  📧 Email: [zrfan9928@gmail.com](mailto:zrfan9928@gmail.com)  
  💬 WeChat: `zrfan9928`

---

## 📚 Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@inproceedings{zuo2027unity,
  title={Unity of Knowledge and Action: Channeling Trust for Self-Evolution in Label-Free Medical VQA},
  author={Zuo, Ruifan and Hu, Guocheng and Li, Jiang and Lei, Xiang and Hu, Zhikun and Gan, Tian},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.


