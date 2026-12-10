# Unity of Knowledge and Action: Channeling Trust for Self-Evolution in Label-Free Medical VQA
##  AAAI27

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-red.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.9+-green.svg)](https://www.python.org/)

Official implementation of **TRACE** (Trust-aware Routing for Adaptive Complementary Self-Evolution) for Label-Free Online Medical Visual Question Answering (Med-VQA).

---

## 📜 The Name: "Unity of Knowledge and Action" (知行合一)

> *"知是行之始，行是知之成。"*
> *"Knowledge is the beginning of action, and action is the completion of knowledge."*
> — Wang Yangming (王阳明), Ming Dynasty philosopher

---

### 中文版 · 龙场悟道

明代大儒王阳明因仗义执言，被贬至贵州龙场驿。彼处万山丛棘、瘴疠横行，随从病倒，他本人亦居洞穴、睡石棺，于绝境中日夜静思。

他早年笃信"格物致知"，曾对竹"格"了七天七夜，直至病倒，却始终未能从外物中求得天理。在龙场，他终于豁然开朗：**天理不在外物，而在本心**——"圣人之道，吾性自足，向之求理于事物者误也。"

由此他提出**知行合一**：知与行并非两件事，知而不行，只是未知；行而无知，只是妄行。真知必能行，真行必有知。

这一思想正与 TRACE 的设计相呼应：模型的"知"（自生成的预测与内生证据）必须导向审慎的"行"（样本级的路由与更新）；唯有知行相济、相互校验，模型才能在无标注的医疗场景中实现安全而可控的自我演化——**知是行之始，行是知之成**。

---

### English Version · Enlightenment at Longchang

Wang Yangming, a great Ming Dynasty philosopher, was banished to Longchang Station in Guizhou for speaking out on behalf of a colleague. There, amid dense mountains, poisonous miasma, and illness among his followers, he lived in a cave and even slept in a stone coffin, meditating day and night in desperate circumstances.

He had long believed in "investigating things to attain knowledge" and once stared at bamboo for seven days and nights attempting to "investigate" it, only to fall ill without ever finding the principle of heaven in external things. At Longchang, he suddenly saw clearly: **the principle of heaven is not in external objects but in one's own mind** — "The way of the sage is self-sufficient in my nature; to seek principle in things, as I once did, is a mistake."

From this he proposed the **unity of knowledge and action** (知行合一): knowledge and action are not two separate things. To know without acting is not yet to know; to act without knowing is merely to act blindly. True knowledge must lead to action, and true action must be grounded in knowledge.

This idea resonates with the design of TRACE: the model's "knowledge" (self-generated predictions and endogenous evidence) must guide cautious "action" (sample-wise routing and updates). Only when knowledge and action reinforce and check each other can the model achieve safe and controllable self-evolution in unlabeled medical settings — **knowledge is the beginning of action, and action is the completion of knowledge**.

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


