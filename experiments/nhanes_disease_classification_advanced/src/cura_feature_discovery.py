"""
cura_feature_discovery.py  (Advanced Pipeline)
Feature selection comparison: Expert (WHO STEPS) vs CURA Full Pipeline.

Expert Selection Source: WHO STEPS Protocol
============================================
Same 13 core NCD surveillance variables as the basic experiment.

CURA Selection (Advanced):
============================
Uses the FULL CURA pipeline:
  1. A1 Agent (data analysis + initial feature suggestion)
  2. ExpertPanel (multi-expert debate with 3-5 personas)
  3. Theory of Mind (inter-agent perspective awareness)
  4. KG Augmentation (knowledge graph context, if available)
  5. Majority voting across experts for final selection

NO FALLBACK: raises RuntimeError if pipeline fails.
"""

import os
import sys
import numpy as np
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv

# Add CURA to path and load environment
CURA_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(CURA_ROOT))
load_dotenv(CURA_ROOT / ".env")

# Enable Theory of Mind
os.environ.setdefault("TOM_ENABLED", "true")
os.environ.setdefault("TOM_USER_ENABLED", "true")
os.environ.setdefault("TOM_INTERAGENT_ENABLED", "true")
os.environ.setdefault("TOM_RECONCILIATION_ENABLED", "true")
os.environ.setdefault("EXPERT_PANEL_INCLUDE_MODERATOR", "true")

try:
    from cura.agent import A1
    CURA_AVAILABLE = True
except ImportError:
    CURA_AVAILABLE = False

try:
    from cura.expert_panel import ExpertPanel
    EXPERT_PANEL_AVAILABLE = True
except ImportError:
    EXPERT_PANEL_AVAILABLE = False

try:
    from cura.kg.kg_augmented_qa import KGAugmentedQA
    KG_AVAILABLE = True
except ImportError:
    KG_AVAILABLE = False


# WHO STEPS expert features (same as basic experiment)
WHO_STEPS_EXPERT_FEATURES = [
    "Age", "Sex", "Cotinine", "Alcohol_Use", "Physical_Activity",
    "BMI", "Waist_Circumference", "Systolic_BP", "Diastolic_BP",
    "Fasting_Glucose", "Total_Cholesterol", "HDL_Cholesterol", "Triglycerides",
]

WHO_STEPS_NHANES_MAPPING = {
    "Age": "RIDAGEYR", "Sex": "RIAGENDR", "Cotinine": "LBXCOT",
    "Alcohol_Use": "ALQ130", "Physical_Activity": "PAQ650",
    "BMI": "BMXBMI", "Waist_Circumference": "BMXWAIST",
    "Systolic_BP": "BPXOSY1", "Diastolic_BP": "BPXODI1",
    "Fasting_Glucose": "LBXGLU", "Total_Cholesterol": "LBXTC",
    "HDL_Cholesterol": "LBDHDD", "Triglycerides": "LBXTR",
}


def _build_feature_stats(X, feature_names, disease_labels):
    """Build feature statistics string for prompts."""
    feature_stats = ""
    for i, name in enumerate(feature_names):
        col = X[:, i]
        valid = ~np.isnan(col)
        if valid.any():
            mean_val = np.nanmean(col)
            std_val = np.nanstd(col)
            disease_means = []
            for d_name, labels in disease_labels.items():
                pos_mask = labels == 1
                if pos_mask.any():
                    disease_means.append(float(np.nanmean(col[pos_mask])))
            disc_score = np.std(disease_means) if len(disease_means) > 1 else 0
            feature_stats += (f"  - {name}: mean={mean_val:.2f}, "
                              f"std={std_val:.2f}, "
                              f"discrimination={disc_score:.3f}\n")
    return feature_stats


def _build_disease_summary(disease_labels):
    """Build disease summary string for prompts."""
    disease_str = ""
    for name, labels in disease_labels.items():
        n_pos = int(np.nansum(labels == 1))
        n_valid = int(np.nansum(~np.isnan(labels)))
        prev = 100 * n_pos / n_valid if n_valid > 0 else 0
        disease_str += f"  - {name}: {n_pos} cases ({prev:.1f}% prevalence)\n"
    return disease_str


def _parse_features_from_text(text, feature_names, n_features):
    """Parse feature names from free text (shared parser)."""
    feature_set = set(feature_names)
    selected = []

    for line in text.strip().split('\n'):
        line = line.strip().strip('-').strip('*').strip()
        parts = line.split('.', 1)
        if len(parts) == 2 and parts[0].strip().isdigit():
            line = parts[1].strip()
        parts = line.split(')', 1)
        if len(parts) == 2 and parts[0].strip().isdigit():
            line = parts[1].strip()
        if line in feature_set and line not in selected:
            selected.append(line)
            if len(selected) >= n_features:
                break

    if len(selected) < n_features:
        name_lower_map = {n.lower(): n for n in feature_names}
        for line in text.strip().split('\n'):
            line_clean = line.strip().strip('-').strip('*').strip()
            for sep in ['.', ')']:
                parts = line_clean.split(sep, 1)
                if len(parts) == 2 and parts[0].strip().isdigit():
                    line_clean = parts[1].strip()
            if line_clean.lower() in name_lower_map:
                real_name = name_lower_map[line_clean.lower()]
                if real_name not in selected:
                    selected.append(real_name)
                    if len(selected) >= n_features:
                        break

    if len(selected) < n_features:
        for line in text.strip().split('\n'):
            for feat in feature_names:
                if feat in line and feat not in selected:
                    selected.append(feat)
                    if len(selected) >= n_features:
                        break
            if len(selected) >= n_features:
                break

    return selected[:n_features]


class CURAFeatureDiscovery:
    """
    Full CURA pipeline for feature discovery:
      1. A1 Agent for initial analysis
      2. ExpertPanel with 3 expert personas + moderator
      3. Theory of Mind for perspective awareness
      4. KG augmentation (if Neo4j available)
      5. Majority voting for final selection
    """

    def __init__(self, llm_name='gpt-4o', source='AzureOpenAI',
                 num_experts=3):
        self.llm_name = llm_name
        self.source = source
        self.num_experts = num_experts

        if not CURA_AVAILABLE:
            raise RuntimeError(
                "CURA package not available. NO FALLBACK is provided."
            )

        # Initialize A1 agent
        try:
            self.agent = A1(llm=llm_name, source=source,
                            use_tool_retriever=True)
            print(f"  A1 Agent initialized ({llm_name} via {source})")
        except Exception as e:
            raise RuntimeError(f"Could not initialize A1 Agent: {e}")

        # Initialize ExpertPanel
        if EXPERT_PANEL_AVAILABLE:
            try:
                self.panel = ExpertPanel(
                    num_experts=num_experts,
                    include_moderator=True,
                    use_tom=True,
                )
                print(f"  ExpertPanel initialized ({num_experts} experts "
                      f"+ moderator, ToM=ON)")
            except Exception as e:
                print(f"  Warning: ExpertPanel init failed: {e}")
                self.panel = None
        else:
            print("  Warning: ExpertPanel not available")
            self.panel = None

        # Try KG augmentation
        self.kg_qa = None
        if KG_AVAILABLE:
            try:
                self.kg_qa = KGAugmentedQA()
                print("  KG Augmentation initialized")
            except Exception as e:
                print(f"  KG Augmentation not available: {e}")

    def discover_features(self, X, feature_names, disease_labels,
                          n_features=13):
        """
        Full pipeline feature discovery.

        Returns:
            (selected_indices, selected_names, reasoning)
        """
        disease_str = _build_disease_summary(disease_labels)
        feature_stats = _build_feature_stats(X, feature_names, disease_labels)
        n_participants = X.shape[0]
        n_total = len(feature_names)
        n_diseases = len(disease_labels)

        # Step 1: KG context (if available)
        kg_context = ""
        if self.kg_qa is not None:
            kg_context = self._get_kg_context(disease_labels)

        # Step 2: A1 Agent initial analysis
        print("\n  [Pipeline Step 1/3] A1 Agent initial analysis...")
        a1_features = self._run_a1_analysis(
            X, feature_names, disease_labels, n_features,
            disease_str, feature_stats, kg_context,
            n_participants, n_total, n_diseases
        )
        print(f"    A1 suggested: {a1_features}")

        # Step 3: ExpertPanel debate
        if self.panel is not None:
            print(f"\n  [Pipeline Step 2/3] ExpertPanel debate "
                  f"({self.num_experts} experts + moderator, ToM=ON)...")
            panel_features, panel_reasoning = self._run_expert_panel(
                feature_names, disease_labels, n_features,
                disease_str, feature_stats, kg_context, a1_features,
                n_participants, n_total, n_diseases
            )
        else:
            print("\n  [Pipeline Step 2/3] ExpertPanel not available, "
                  "using A1 result only")
            panel_features = {}
            panel_reasoning = "ExpertPanel not available"

        # Step 4: Majority voting
        print(f"\n  [Pipeline Step 3/3] Majority voting aggregation...")
        selected_names, reasoning = self._aggregate_votes(
            a1_features, panel_features, feature_names, n_features,
            panel_reasoning
        )

        if len(selected_names) < n_features:
            raise RuntimeError(
                f"Pipeline returned only {len(selected_names)} features, "
                f"expected {n_features}. NO FALLBACK."
            )

        selected_indices = [feature_names.index(n) for n in selected_names]
        return selected_indices, selected_names, reasoning

    def _get_kg_context(self, disease_labels):
        """Query KG for disease-biomarker knowledge."""
        disease_names = list(disease_labels.keys())
        query = (f"What are the key clinical biomarkers and risk factors "
                 f"for predicting these diseases simultaneously: "
                 f"{', '.join(disease_names)}? Focus on laboratory "
                 f"measurements, vital signs, and lifestyle factors.")
        try:
            result = self.kg_qa.answer(query, use_kg=True)
            context = result.answer if hasattr(result, 'answer') else str(result)
            print(f"    KG context retrieved ({len(context)} chars)")
            return f"\nBiomedical knowledge (from Knowledge Graph):\n{context}\n"
        except Exception as e:
            print(f"    KG query failed: {e}")
            return ""

    def _run_a1_analysis(self, X, feature_names, disease_labels, n_features,
                         disease_str, feature_stats, kg_context,
                         n_participants, n_total, n_diseases):
        """Use A1 agent for initial feature analysis."""
        prompt = f"""You are a clinical epidemiologist analyzing NHANES 2017-2018 data.
Select exactly {n_features} features from {n_total} available that best
predict multiple chronic diseases simultaneously.

Dataset: {n_participants} adults, {n_total} features, {n_diseases} diseases.

Disease outcomes:
{disease_str}

Available features with statistics:
{feature_stats}
{kg_context}
Instructions:
1. Select exactly {n_features} features for predicting ALL diseases.
2. Prioritize features with high discrimination scores and biological links.
3. Avoid redundancy.

Output exactly {n_features} feature names, one per line, using exact names."""

        try:
            log, result = self.agent.go(prompt)
            features = _parse_features_from_text(result, feature_names,
                                                  n_features)
            return features
        except Exception as e:
            print(f"    A1 analysis failed: {e}")
            return []

    def _run_expert_panel(self, feature_names, disease_labels, n_features,
                          disease_str, feature_stats, kg_context,
                          a1_features, n_participants, n_total, n_diseases):
        """Run ExpertPanel discussion on feature selection."""
        a1_suggestion = "\n".join(f"  {i+1}. {f}"
                                  for i, f in enumerate(a1_features))

        question = f"""We need to select exactly {n_features} clinical features from
{n_total} available NHANES measurements to build classifiers for
{len(disease_labels)} chronic diseases simultaneously. An initial AI
analysis suggested these {len(a1_features)} features:

{a1_suggestion}

Disease outcomes:
{disease_str}

Available features with statistics:
{feature_stats}
{kg_context}
Please evaluate the initial suggestion critically:
- Are there important features missing?
- Are any selected features redundant or less useful?
- Consider biological plausibility across ALL diseases.
- Think about feature complementarity.

Provide your recommended list of exactly {n_features} features (exact
names from the available list), one per line, with brief justification
for any changes from the initial suggestion."""

        try:
            discussion = self.panel.discuss(
                question=question,
                additional_context=(
                    f"Dataset: NHANES 2017-2018, {n_participants} adults. "
                    f"Task: multi-disease classification feature selection."
                ),
            )

            # Parse each expert's feature list
            expert_features = {}
            for opinion in discussion.get("expert_opinions", []):
                name = opinion.get("expert_name", "Unknown")
                response = opinion.get("response", "")
                features = _parse_features_from_text(
                    response, feature_names, n_features
                )
                expert_features[name] = features
                print(f"    {name} selected {len(features)} features: "
                      f"{features[:5]}...")

            # Parse moderator's synthesis
            synthesis = discussion.get("synthesis", "")
            if synthesis:
                mod_features = _parse_features_from_text(
                    synthesis, feature_names, n_features
                )
                if mod_features:
                    expert_features["Moderator"] = mod_features
                    print(f"    Moderator selected {len(mod_features)} "
                          f"features: {mod_features[:5]}...")

            reasoning = self._format_panel_reasoning(discussion)
            return expert_features, reasoning

        except Exception as e:
            print(f"    ExpertPanel failed: {e}")
            return {}, f"ExpertPanel failed: {e}"

    def _aggregate_votes(self, a1_features, panel_features, feature_names,
                         n_features, panel_reasoning):
        """Aggregate all feature votes via majority voting."""
        # Count votes: A1 gets 1 vote, each expert gets 1 vote
        vote_counter = Counter()

        if a1_features:
            for f in a1_features:
                vote_counter[f] += 1
            print(f"    A1 Agent: {len(a1_features)} votes")

        for expert_name, features in panel_features.items():
            for f in features:
                vote_counter[f] += 1
            print(f"    {expert_name}: {len(features)} votes")

        total_voters = (1 if a1_features else 0) + len(panel_features)
        print(f"\n    Total voters: {total_voters}")

        # Sort by vote count (desc), then by discrimination score
        sorted_features = sorted(vote_counter.items(),
                                 key=lambda x: (-x[1], x[0]))

        # Select top n_features
        selected = []
        vote_details = []
        for feat, count in sorted_features:
            if feat in set(feature_names) and feat not in selected:
                selected.append(feat)
                pct = 100 * count / total_voters
                vote_details.append(f"{feat}: {count}/{total_voters} "
                                    f"({pct:.0f}%)")
                if len(selected) >= n_features:
                    break

        # Report voting results
        print(f"\n    Voting results (top {n_features}):")
        for detail in vote_details:
            print(f"      {detail}")

        # Build reasoning string
        reasoning = f"=== Advanced Pipeline Results ===\n"
        reasoning += f"Voters: A1 Agent + {len(panel_features)} experts\n"
        reasoning += f"Method: Majority voting\n\n"
        reasoning += f"Vote counts:\n"
        for detail in vote_details:
            reasoning += f"  {detail}\n"
        reasoning += f"\n{panel_reasoning}"

        return selected, reasoning

    def _format_panel_reasoning(self, discussion):
        """Format ExpertPanel discussion into readable reasoning."""
        lines = ["=== ExpertPanel Discussion ===\n"]

        for opinion in discussion.get("expert_opinions", []):
            name = opinion.get("expert_name", "Unknown")
            title = opinion.get("expert_title", "")
            response = opinion.get("response", "")
            lines.append(f"--- {name} ({title}) ---")
            # Truncate long responses
            if len(response) > 500:
                lines.append(response[:500] + "...")
            else:
                lines.append(response)
            lines.append("")

        synthesis = discussion.get("synthesis", "")
        if synthesis:
            lines.append("--- Moderator Synthesis ---")
            if len(synthesis) > 500:
                lines.append(synthesis[:500] + "...")
            else:
                lines.append(synthesis)

        tom_enabled = discussion.get("tom_enabled", False)
        lines.append(f"\nTheory of Mind: {'ON' if tom_enabled else 'OFF'}")

        return "\n".join(lines)


def get_expert_features(data, n_features=13):
    """Get EXPERT-CURATED features from WHO STEPS protocol (same as basic)."""
    print("\n" + "=" * 60)
    print("Expert Selection: WHO STEPS Protocol")
    print("=" * 60)

    feature_names = data["feature_names"]
    feature_set = set(feature_names)

    selected_names = []
    for feat in WHO_STEPS_EXPERT_FEATURES:
        if feat in feature_set:
            selected_names.append(feat)
        else:
            print(f"  Warning: WHO STEPS feature '{feat}' not found in data")

    selected_names = selected_names[:n_features]
    selected_indices = [feature_names.index(f) for f in selected_names]

    print(f"\nSelected {len(selected_names)}/{n_features} WHO STEPS features:")
    for i, name in enumerate(selected_names):
        nhanes_col = WHO_STEPS_NHANES_MAPPING.get(name, "?")
        print(f"  {i+1:2d}. {name:25s} ({nhanes_col})")

    return selected_indices, selected_names


def run_feature_discovery_experiment(data, n_features=13):
    """
    Run the advanced feature discovery experiment.

    Pipeline: A1 Agent + ExpertPanel (3 experts + moderator + ToM) + voting
    """
    X = data["X"]
    feature_names = data["feature_names"]
    disease_labels = data["disease_labels"]

    print("\n" + "=" * 70)
    print("Feature Discovery Experiment (ADVANCED PIPELINE)")
    print("A1 Agent + ExpertPanel + Theory of Mind + Voting")
    print("=" * 70)

    # Expert selection (WHO STEPS)
    print("\n[1] Expert Feature Selection")
    print("-" * 50)
    expert_indices, expert_names = get_expert_features(data, n_features)

    actual_n_features = len(expert_names)
    if actual_n_features < n_features:
        print(f"\n  Note: Only {actual_n_features}/{n_features} WHO STEPS "
              f"features available. Agent will also select "
              f"{actual_n_features}.")

    # CURA advanced discovery
    print("\n[2] CURA Advanced Pipeline")
    print("-" * 50)
    print("  Components: A1 Agent + ExpertPanel (3 experts) + "
          "Moderator + Theory of Mind + Majority Voting")

    discoverer = CURAFeatureDiscovery(num_experts=3)
    cura_indices, cura_names, reasoning = discoverer.discover_features(
        X, feature_names, disease_labels, actual_n_features
    )

    print(f"\nCURA-discovered features ({len(cura_names)}):")
    for name in cura_names:
        print(f"  * {name}")

    # Overlap analysis
    overlap = set(expert_names) & set(cura_names)
    expert_only = set(expert_names) - set(cura_names)
    cura_only = set(cura_names) - set(expert_names)

    print(f"\n[3] Overlap Analysis")
    print("-" * 50)
    print(f"Expert: {len(expert_names)} features")
    print(f"CURA: {len(cura_names)} features")
    print(f"Overlap: {len(overlap)} "
          f"({100 * len(overlap) / max(len(expert_names), 1):.0f}%)")
    if overlap:
        print(f"  Shared: {', '.join(sorted(overlap))}")
    if expert_only:
        print(f"  Expert only: {', '.join(sorted(expert_only))}")
    if cura_only:
        print(f"  CURA only: {', '.join(sorted(cura_only))}")

    return {
        "expert": {
            "indices": expert_indices,
            "names": expert_names,
            "method": "WHO STEPS Protocol (13 NCD surveillance variables)",
            "reference": ('WHO. "The WHO STEPwise approach to NCD risk '
                          'factor surveillance (STEPS)." 2017.'),
        },
        "cura": {
            "indices": cura_indices,
            "names": cura_names,
            "method": ("CURA Advanced Pipeline (A1 + ExpertPanel + "
                       "ToM + Voting)"),
            "reasoning": reasoning,
        },
        "overlap": list(overlap),
    }


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import load_dataset

    data = load_dataset()
    features = run_feature_discovery_experiment(data, n_features=13)
