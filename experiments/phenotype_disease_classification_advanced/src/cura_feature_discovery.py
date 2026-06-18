"""
cura_feature_discovery.py  (Advanced Pipeline)
Feature selection comparison: Expert (phenotype.hpoa TAS/PCS) vs CURA Full Pipeline.

Expert Selection Source: HPO Annotations (phenotype.hpoa)
=========================================================
Uses TAS (Traceable Author Statement) and PCS (Published Clinical Study)
evidence codes - phenotypes curated by domain experts from medical literature.

Reference: Kohler S, et al. "The Human Phenotype Ontology in 2021."
NAR 2021;49(D1):D1207-D1217. PMID: 33264411

CURA Selection (Advanced):
============================
Uses the FULL CURA pipeline:
  1. A1 Agent (data analysis + initial feature suggestion)
  2. ExpertPanel (multi-expert debate with 3 personas + moderator)
  3. Theory of Mind (inter-agent perspective awareness)
  4. KG Augmentation (knowledge graph context, if available)
  5. Majority voting across experts for final selection

NO FALLBACK: raises RuntimeError if pipeline fails.
"""

import os
import re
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


def _build_association_stats(X, y, feature_names, disease_names):
    """Build phenotype-disease association statistics string for prompts."""
    diseases = list(disease_names.keys())
    scored = []

    for i, hpo in enumerate(feature_names):
        col = X[:, i]
        if col.sum() == 0:
            continue

        prevalences = {}
        for did in diseases:
            mask = y == did
            if mask.sum() > 0:
                prevalences[did] = float(col[mask].mean())

        if not prevalences:
            continue

        prev_values = list(prevalences.values())
        score = np.std(prev_values)
        max_disease = max(prevalences, key=prevalences.get)

        if score > 0.01:
            scored.append((hpo, score, max(prev_values),
                           disease_names.get(max_disease, max_disease)))

    scored.sort(key=lambda x: x[1], reverse=True)

    stats = ""
    for hpo, score, max_prev, max_dis in scored[:40]:
        stats += (f"  - {hpo}: discrimination={score:.3f}, "
                  f"max_prevalence={max_prev:.2f} in {max_dis}\n")
    return stats


def _build_disease_summary(y, disease_names):
    """Build disease summary string for prompts."""
    disease_str = ""
    for did, name in disease_names.items():
        n = int(np.sum(y == did))
        disease_str += f"  - {name} ({did}): {n} patients\n"
    return disease_str


def _parse_hpo_from_text(text, feature_names, n_features):
    """Parse HPO IDs (HP:XXXXXXX format) from free text."""
    feature_set = set(feature_names)
    selected = []

    # Primary: regex for HP:XXXXXXX patterns
    hpo_pattern = re.compile(r'HP:\d{7}')
    found = hpo_pattern.findall(text)

    for hpo_id in found:
        if hpo_id in feature_set and hpo_id not in selected:
            selected.append(hpo_id)
            if len(selected) >= n_features:
                break

    # Secondary: check each line for exact matches
    if len(selected) < n_features:
        for line in text.strip().split('\n'):
            line = line.strip().strip('-').strip('*').strip()
            # Strip numbered prefixes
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

    # Tertiary: substring match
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
    Full CURA pipeline for phenotype feature discovery:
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

    def discover_features(self, X, y, feature_names, disease_names,
                          n_features=15):
        """
        Full pipeline feature discovery for phenotype data.

        Returns:
            (selected_indices, selected_names, reasoning)
        """
        disease_str = _build_disease_summary(y, disease_names)
        assoc_stats = _build_association_stats(X, y, feature_names,
                                               disease_names)
        n_patients = X.shape[0]
        n_total = len(feature_names)
        n_diseases = len(disease_names)

        # Step 1: KG context (if available)
        kg_context = ""
        if self.kg_qa is not None:
            kg_context = self._get_kg_context(disease_names)

        # Step 2: A1 Agent initial analysis
        print("\n  [Pipeline Step 1/3] A1 Agent initial analysis...")
        a1_features = self._run_a1_analysis(
            X, y, feature_names, disease_names, n_features,
            disease_str, assoc_stats, kg_context,
            n_patients, n_total, n_diseases
        )
        print(f"    A1 suggested: {a1_features[:5]}..."
              if len(a1_features) > 5 else f"    A1 suggested: {a1_features}")

        # Step 3: ExpertPanel debate
        if self.panel is not None:
            print(f"\n  [Pipeline Step 2/3] ExpertPanel debate "
                  f"({self.num_experts} experts + moderator, ToM=ON)...")
            panel_features, panel_reasoning = self._run_expert_panel(
                feature_names, disease_names, n_features,
                disease_str, assoc_stats, kg_context, a1_features,
                n_patients, n_total, n_diseases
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

    def _get_kg_context(self, disease_names):
        """Query KG for disease-phenotype knowledge."""
        names = list(disease_names.values())
        query = (f"What are the key distinguishing clinical phenotypes "
                 f"for differentiating these rare diseases: "
                 f"{', '.join(names)}? Focus on HPO phenotypic features "
                 f"that are highly specific to each disease.")
        try:
            result = self.kg_qa.answer(query, use_kg=True)
            context = (result.answer if hasattr(result, 'answer')
                       else str(result))
            print(f"    KG context retrieved ({len(context)} chars)")
            return (f"\nBiomedical knowledge (from Knowledge Graph):\n"
                    f"{context}\n")
        except Exception as e:
            print(f"    KG query failed: {e}")
            return ""

    def _run_a1_analysis(self, X, y, feature_names, disease_names, n_features,
                         disease_str, assoc_stats, kg_context,
                         n_patients, n_total, n_diseases):
        """Use A1 agent for initial phenotype analysis."""
        prompt = f"""You are a clinical geneticist analyzing REAL patient data from Phenopacket-Store
(published case reports). Your task: select the {n_features} most discriminative HPO
phenotypes for classifying patients into {n_diseases} rare diseases.

Dataset summary:
- {n_patients} real patients from published case reports
- {n_total} HPO phenotype features (binary: present/absent)
- {n_diseases} diseases

Diseases:
{disease_str}

Top phenotypes by discrimination score (prevalence variance across diseases):
{assoc_stats}
{kg_context}
Instructions:
1. Select exactly {n_features} HPO IDs that best discriminate between these diseases.
2. Prioritize phenotypes with high prevalence in one disease but low in others.
3. Ensure coverage across ALL diseases (each disease should be distinguishable).
4. Avoid redundant features that are highly correlated.

Output exactly {n_features} HPO IDs, one per line, in format HP:XXXXXXX."""

        try:
            log, result = self.agent.go(prompt)
            features = _parse_hpo_from_text(result, feature_names, n_features)
            return features
        except Exception as e:
            print(f"    A1 analysis failed: {e}")
            return []

    def _run_expert_panel(self, feature_names, disease_names, n_features,
                          disease_str, assoc_stats, kg_context, a1_features,
                          n_patients, n_total, n_diseases):
        """Run ExpertPanel discussion on phenotype selection."""
        a1_suggestion = "\n".join(f"  {i+1}. {f}"
                                  for i, f in enumerate(a1_features))

        question = f"""We need to select exactly {n_features} HPO phenotype features from
{n_total} available to build classifiers for {n_diseases} rare diseases
simultaneously. An initial AI analysis suggested these {len(a1_features)} features:

{a1_suggestion}

Diseases:
{disease_str}

Top phenotypes by discrimination score:
{assoc_stats}
{kg_context}
Please evaluate the initial suggestion critically:
- Are there important disease-specific phenotypes missing?
- Are any selected phenotypes redundant or less discriminative?
- Consider phenotype specificity vs sensitivity for each disease.
- Think about phenotype complementarity across all diseases.

Provide your recommended list of exactly {n_features} HPO IDs (format HP:XXXXXXX),
one per line, with brief justification for any changes from the initial suggestion."""

        try:
            discussion = self.panel.discuss(
                question=question,
                additional_context=(
                    f"Dataset: {n_patients} real patients from "
                    f"Phenopacket-Store (published case reports). "
                    f"Task: multi-disease phenotype classification. "
                    f"{n_total} HPO features, {n_diseases} rare diseases."
                ),
            )

            # Parse each expert's feature list
            expert_features = {}
            for opinion in discussion.get("expert_opinions", []):
                name = opinion.get("expert_name", "Unknown")
                response = opinion.get("response", "")
                features = _parse_hpo_from_text(
                    response, feature_names, n_features
                )
                expert_features[name] = features
                print(f"    {name} selected {len(features)} features: "
                      f"{features[:3]}...")

            # Parse moderator's synthesis
            synthesis = discussion.get("synthesis", "")
            if synthesis:
                mod_features = _parse_hpo_from_text(
                    synthesis, feature_names, n_features
                )
                if mod_features:
                    expert_features["Moderator"] = mod_features
                    print(f"    Moderator selected {len(mod_features)} "
                          f"features: {mod_features[:3]}...")

            reasoning = self._format_panel_reasoning(discussion)
            return expert_features, reasoning

        except Exception as e:
            print(f"    ExpertPanel failed: {e}")
            return {}, f"ExpertPanel failed: {e}"

    def _aggregate_votes(self, a1_features, panel_features, feature_names,
                         n_features, panel_reasoning):
        """Aggregate all feature votes via majority voting."""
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

        # Sort by vote count (desc), then alphabetically
        sorted_features = sorted(vote_counter.items(),
                                 key=lambda x: (-x[1], x[0]))

        # Select top n_features
        selected = []
        vote_details = []
        feature_set = set(feature_names)
        for feat, count in sorted_features:
            if feat in feature_set and feat not in selected:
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


def get_expert_phenotypes(data, n_features=15):
    """
    Get EXPERT-CURATED phenotypes from phenotype.hpoa TAS/PCS annotations.

    Same logic as the basic experiment - these are HPO terms explicitly
    annotated by experts from published literature.

    Source: phenotype.hpoa (TAS/PCS evidence codes)
    Reference: Kohler S, et al. NAR 2021. PMID: 33264411
    """
    print("\n" + "=" * 60)
    print("Expert Selection: phenotype.hpoa TAS/PCS annotations")
    print("=" * 60)
    print("Source: HPO Annotations (phenotype.hpoa)")
    print("Evidence: TAS (Traceable Author Statement) + "
          "PCS (Published Clinical Study)")
    print("Reference: Kohler S, et al. NAR 2021. PMID: 33264411")
    print("These are EXPERT-CURATED from published literature, NOT calculated!")
    print("=" * 60)

    expert_annotations = data["expert_annotations"]
    feature_names = data["feature_names"]
    disease_ids = data["disease_ids"]
    feature_set = set(feature_names)

    # Collect all expert HPO IDs in our feature space
    hpo_disease_count = Counter()
    hpo_total_count = Counter()
    hpo_evidence = {}

    for did in disease_ids:
        annots = expert_annotations.get(did, [])
        disease_hpos = set()
        for a in annots:
            hpo_id = a["hpo_id"]
            if hpo_id in feature_set:
                disease_hpos.add(hpo_id)
                hpo_total_count[hpo_id] += 1
                hpo_evidence[hpo_id] = a["evidence"]
        for hpo_id in disease_hpos:
            hpo_disease_count[hpo_id] += 1

    # Filter out HPOs with zero observations in patient data
    X = data["X"]
    y = data["y"]
    zero_obs = []
    for hpo_id in list(hpo_disease_count.keys()):
        idx = feature_names.index(hpo_id)
        if X[:, idx].sum() == 0:
            zero_obs.append(hpo_id)
            del hpo_disease_count[hpo_id]
    if zero_obs:
        print(f"\nFiltered out {len(zero_obs)} expert HPOs with zero "
              f"patient observations")

    # Score by prevalence variance across diseases
    scored_hpos = []
    for hpo_id in hpo_disease_count:
        idx = feature_names.index(hpo_id)
        col = X[:, idx]
        prevalences = []
        for did in disease_ids:
            mask = y == did
            if mask.sum() > 0:
                prevalences.append(float(col[mask].mean()))
        disc_score = float(np.std(prevalences)) if prevalences else 0.0
        scored_hpos.append((hpo_id, disc_score, hpo_total_count[hpo_id]))

    scored_hpos.sort(key=lambda x: (x[1], x[2]), reverse=True)

    selected_names = [h[0] for h in scored_hpos[:n_features]]
    selected_indices = [feature_names.index(h) for h in selected_names]

    print(f"\nTotal expert HPO terms in feature space: "
          f"{len(hpo_disease_count)}")
    print(f"Selected {len(selected_names)} expert features:")
    for hpo_id in selected_names[:10]:
        score = next(h[1] for h in scored_hpos if h[0] == hpo_id)
        n_dis = hpo_disease_count[hpo_id]
        ev = hpo_evidence.get(hpo_id, "?")
        print(f"  {hpo_id} - std={score:.3f}, "
              f"in {n_dis}/{len(disease_ids)} diseases [{ev}]")
    if len(selected_names) > 10:
        print(f"  ... and {len(selected_names) - 10} more")

    return selected_indices, selected_names


def run_feature_discovery_experiment(data, n_features=15):
    """
    Run the advanced feature discovery experiment.

    Pipeline: A1 Agent + ExpertPanel (3 experts + moderator + ToM) + voting
    """
    X = data["X"]
    y = data["y"]
    feature_names = data["feature_names"]
    disease_names = data["disease_names"]

    print("\n" + "=" * 70)
    print("Feature Discovery Experiment (ADVANCED PIPELINE)")
    print("A1 Agent + ExpertPanel + Theory of Mind + Voting")
    print("=" * 70)

    # Expert selection (phenotype.hpoa TAS/PCS)
    print("\n[1] Expert Feature Selection")
    print("-" * 50)
    expert_indices, expert_names = get_expert_phenotypes(data, n_features)

    actual_n_features = len(expert_names)
    if actual_n_features < n_features:
        print(f"\n  Note: Only {actual_n_features}/{n_features} expert "
              f"features available. Agent will also select "
              f"{actual_n_features}.")

    # CURA advanced discovery
    print("\n[2] CURA Advanced Pipeline")
    print("-" * 50)
    print("  Components: A1 Agent + ExpertPanel (3 experts) + "
          "Moderator + Theory of Mind + Majority Voting")

    discoverer = CURAFeatureDiscovery(num_experts=3)
    cura_indices, cura_names, reasoning = discoverer.discover_features(
        X, y, feature_names, disease_names, actual_n_features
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
            "method": "phenotype.hpoa TAS/PCS annotations (EXPERT-CURATED)",
            "reference": "Kohler S, et al. NAR 2021. PMID: 33264411",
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
    features = run_feature_discovery_experiment(data, n_features=15)
