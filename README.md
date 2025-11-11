# IGSRec (IEEE Access)

## Paper - [[IEEE Access]](#) (Link to be updated)
- Interaction-Grounded Semantic Graph Refinement for LLM-based Recommendation, **IEEE Access**, 2025.

![Framework](./build_resources/overall_architecture.png)

## Overview
IGSRec is an LLM-based recommender system that constructs interaction-grounded semantic graphs to capture higher-order semantic and collaborative patterns. By aligning profile-based connections with observed user-item interactions, IGSRec addresses the preference gap and semantic distortion issues in traditional semantic graph construction, achieving state-of-the-art performance on Amazon Review benchmarks.

---

## Quick Start

### Prerequisites

**Install dependencies using conda:**
```bash
conda env create -f environment.yml
conda activate igsrec-env
```

### Step 1: Generate User/Item Profiles

Generate semantic profiles for users and items using OpenAI API:

```bash
# 1. Set your OpenAI API key in generate_profiles.py (line 12)
# OPENAI_API_KEY = "your-api-key-here"

# 2. Generate profiles for each dataset
python generate_profiles.py --data_dir ./data/toys
python generate_profiles.py --data_dir ./data/sports
python generate_profiles.py --data_dir ./data/beauty
```

**Output:** `user_item_profile.json` in each dataset directory containing:
- User profiles: Semantic descriptions of user preferences
- Item profiles: Semantic descriptions of item attributes

**Options:**
- `--data_dir`: Dataset directory (required)
- `--model`: OpenAI model (default: gpt-4o-mini)

### Step 2: Semantic Graph Refinement

(Module documentation to be updated)

### Step 3: Train and Test IGSRec

#### Pretraining
```bash
# Set OpenAI API key in pretrain.py (line 12)
# OPENAI_API_KEY = "your-api-key-here"

python pretrain.py --data_dir ./data/{dataset}/ --cuda --batch_size 64 --checkpoint ./checkpoints/{dataset}/
```

**Key Parameters:**
- `--alpha`: Weight for interaction graph embeddings
- `--beta`: Weight for refined semantic graph embeddings

**Note:** Profile embeddings are generated during pretraining using the OpenAI API and cached as `profile_embedding.pkl`.

#### Inference

**Direct Top-N Recommendation:**
```bash
python direct.py --data_dir ./data/{dataset}/ --cuda --batch_size 32 --checkpoint ./checkpoints/{dataset}/
```

**Sequential Re-ranking:**
```bash
python seq_reranker.py --data_dir ./data/{dataset}/ --cuda --batch_size 32 --checkpoint ./checkpoints/{dataset}/
```

---

## Datasets

Three Amazon review datasets are supported:
- **Sports and Outdoors** (sports)
- **Beauty** (beauty)
- **Toys and Games** (toys)

Each dataset directory should contain:
- `explanation.json` - User reviews and interactions
- `user_item_profile.json` - Generated semantic profiles (from Step 1)
- `sequential.txt` - Sequential interaction data
- `negative.txt` - Negative samples
- `datamaps.json` - Data mappings
- `refined_semantic_graph.npz` - Refined semantic graph (from Step 2)

---

## Model Parameters

Hyperparameters for different datasets:

| Dataset | α (alpha) | β (beta) | σ (sigma) | L (layers) |
|---------|-----------|----------|-----------|------------|
| Sports  | 11        | 11       | 5         | 4          |
| Beauty  | 13        | 13       | 5         | 4          |
| Toys    | 11        | 11       | 5         | 4          |

---

## Model Checkpoints

Pre-trained model checkpoints will be available on Google Drive (https://drive.google.com/drive/folders/1yf_mSk1Kg-VRSwAtp1Tf72yG0nCEn0g7?usp=drive_link).

---

## Acknowledgement

- Code references: [P5](https://github.com/jeykigung/P5), [POD](https://github.com/lileipisces/POD), [ELMRec](https://github.com/WangXFng/ELMRec/tree/main)

---

## Contact

If you have any questions, please feel free to open an issue or contact us.

---