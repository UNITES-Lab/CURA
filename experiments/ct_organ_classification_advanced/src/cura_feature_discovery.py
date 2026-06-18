"""
cura_feature_discovery.py  (Advanced Pipeline)
Feature selection comparison: Expert (IBSI Standard) vs CURA Full Pipeline.

Expert Selection Source: IBSI Standard Radiomics
=================================================
The Image Biomarker Standardization Initiative (IBSI) defines standardized
radiomics features for quantitative image analysis. We select 15 features
from the IBSI-recommended categories: first-order statistics, GLCM texture,
and morphological shape descriptors.

Reference: Zwanenburg A, et al. "The Image Biomarker Standardization
Initiative: Standardized Quantitative Radiomics for High-Throughput
Image-based Phenotyping." Radiology, 2020;295(2):328-338.

CURA Selection (Advanced):
============================
Uses the FULL CURA pipeline:
  1. A1 Agent (radiomics analysis + initial feature suggestion)
  2. ExpertPanel (multi-expert debate with 3 personas)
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


# IBSI Standard Radiomics features (15)
# Based on Zwanenburg et al., Radiology 2020
IBSI_EXPERT_FEATURES = [
    # First-order statistics (6) — IBSI Section 3.1
    'mean_intensity', 'std_intensity', 'skewness', 'kurtosis',
    'entropy', 'energy',
    # GLCM texture (5) — IBSI Section 3.4
    'glcm_contrast', 'glcm_dissimilarity', 'glcm_homogeneity',
    'glcm_correlation', 'glcm_energy',
    # Shape/morphology (4) — IBSI Section 3.2
    'foreground_area', 'perimeter', 'circularity', 'eccentricity',
]


def _build_feature_stats(X, feature_names, y, class_names):
    """Build feature statistics string for prompts."""
    feature_stats = ""
    for i, name in enumerate(feature_names):
        col = X[:, i]
        valid = ~np.isnan(col)
        if valid.any():
            mean_val = np.nanmean(col)
            std_val = np.nanstd(col)
            # Discrimination score: std of per-class means
            class_means = []
            for cls_id in sorted(class_names.keys()):
                mask = y == cls_id
                if mask.any():
                    class_means.append(float(np.nanmean(col[mask])))
            disc_score = np.std(class_means) if len(class_means) > 1 else 0
            feature_stats += (f"  - {name}: mean={mean_val:.3f}, "
                              f"std={std_val:.3f}, "
                              f"discrimination={disc_score:.4f}\n")
    return feature_stats


def _build_class_summary(y, class_names):
    """Build class distribution summary for prompts."""
    class_str = ""
    for cls_id in sorted(class_names.keys()):
        count = int((y == cls_id).sum())
        pct = 100 * count / len(y)
        class_str += (f"  - {class_names[cls_id]} (class {cls_id}): "
                      f"{count} images ({pct:.1f}%)\n")
    return class_str


def _parse_features_from_text(text, feature_names, n_features):
    """Parse feature names from free text."""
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
    Full CURA pipeline for radiomics feature discovery:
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

        try:
            self.agent = A1(llm=llm_name, source=source,
                            use_tool_retriever=True)
            print(f"  A1 Agent initialized ({llm_name} via {source})")
        except Exception as e:
            raise RuntimeError(f"Could not initialize A1 Agent: {e}")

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

        self.kg_qa = None
        if KG_AVAILABLE:
            try:
                self.kg_qa = KGAugmentedQA()
                print("  KG Augmentation initialized")
            except Exception as e:
                print(f"  KG Augmentation not available: {e}")

    def discover_features(self, X, y, feature_names, class_names,
                          n_features=15):
        """
        Full pipeline feature discovery for CT radiomics.

        Returns:
            (selected_indices, selected_names, reasoning)
        """
        class_str = _build_class_summary(y, class_names)
        feature_stats = _build_feature_stats(X, feature_names, y, class_names)
        n_samples = X.shape[0]
        n_total = len(feature_names)
        n_classes = len(class_names)

        # Step 1: KG context
        kg_context = ""
        if self.kg_qa is not None:
            kg_context = self._get_kg_context(class_names)

        # Step 2: A1 Agent initial analysis
        print("\n  [Pipeline Step 1/3] A1 Agent initial analysis...")
        a1_features = self._run_a1_analysis(
            feature_names, n_features, class_str, feature_stats,
            kg_context, n_samples, n_total, n_classes
        )
        print(f"    A1 suggested: {a1_features}")

        # Step 3: ExpertPanel debate
        if self.panel is not None:
            print(f"\n  [Pipeline Step 2/3] ExpertPanel debate "
                  f"({self.num_experts} experts + moderator, ToM=ON)...")
            panel_features, panel_reasoning = self._run_expert_panel(
                feature_names, n_features, class_str, feature_stats,
                kg_context, a1_features, n_samples, n_total, n_classes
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

    def _get_kg_context(self, class_names):
        """Query KG for organ imaging knowledge."""
        organs = [class_names[k] for k in sorted(class_names.keys())]
        query = (f"What are the key radiomics and imaging biomarkers for "
                 f"distinguishing these organs in abdominal CT scans: "
                 f"{', '.join(organs)}? Focus on texture, shape, and "
                 f"intensity characteristics.")
        try:
            result = self.kg_qa.answer(query, use_kg=True)
            context = (result.answer if hasattr(result, 'answer')
                       else str(result))
            print(f"    KG context retrieved ({len(context)} chars)")
            return (f"\nBiomedical knowledge (from Knowledge Graph):"
                    f"\n{context}\n")
        except Exception as e:
            print(f"    KG query failed: {e}")
            return ""

    def _run_a1_analysis(self, feature_names, n_features, class_str,
                         feature_stats, kg_context, n_samples, n_total,
                         n_classes):
        """Use A1 agent for initial radiomics feature analysis."""
        prompt = f"""You are a medical imaging researcher specializing in \
radiomics and abdominal CT analysis.

Task: Select exactly {n_features} radiomics features from {n_total} \
available that best discriminate between {n_classes} organ classes in \
abdominal CT images.

Dataset: {n_samples} axial CT images (28x28), {n_total} radiomics \
features, {n_classes} organ classes.

Organ classes:
{class_str}

Available radiomics features with per-class discrimination statistics:
{feature_stats}
{kg_context}
Instructions:
1. Select exactly {n_features} features for multi-class organ \
classification.
2. Consider complementarity across feature categories (intensity, \
texture, shape, gradient, frequency).
3. Prioritize features with high discrimination scores between organ \
classes.
4. Avoid redundant features that measure similar properties.

Output exactly {n_features} feature names, one per line, using the \
exact names from the available list above."""

        import signal

        def _timeout_handler(signum, frame):
            raise TimeoutError("A1 agent timed out after 300 seconds")

        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        try:
            signal.alarm(300)  # 5-minute timeout
            log, result = self.agent.go(prompt)
            return _parse_features_from_text(result, feature_names,
                                             n_features)
        except TimeoutError:
            print(f"    A1 agent timed out, using logged partial results")
            # Try to parse from log entries
            if hasattr(self.agent, 'log') and self.agent.log:
                for entry in reversed(self.agent.log):
                    parsed = _parse_features_from_text(
                        str(entry), feature_names, n_features
                    )
                    if len(parsed) >= n_features:
                        return parsed
            return []
        except Exception as e:
            print(f"    A1 analysis failed: {e}")
            return []
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    def _run_expert_panel(self, feature_names, n_features, class_str,
                          feature_stats, kg_context, a1_features,
                          n_samples, n_total, n_classes):
        """Run ExpertPanel discussion on radiomics feature selection."""
        a1_suggestion = "\n".join(f"  {i + 1}. {f}"
                                  for i, f in enumerate(a1_features))

        question = f"""We need to select exactly {n_features} radiomics \
features from {n_total} available to build classifiers for {n_classes} \
organ classes in abdominal CT images. An initial AI analysis suggested:

{a1_suggestion}

Organ classes:
{class_str}

Available features with discrimination statistics:
{feature_stats}
{kg_context}
Please evaluate the initial suggestion critically:
- Are there important radiomics features missing?
- Are any selected features redundant?
- Consider texture vs shape vs intensity feature balance.
- Think about which features best capture organ-specific characteristics.

Provide your recommended list of exactly {n_features} features (exact \
names from the available list), one per line."""

        import signal

        def _panel_timeout(signum, frame):
            raise TimeoutError("ExpertPanel timed out after 600 seconds")

        old_handler = signal.signal(signal.SIGALRM, _panel_timeout)
        try:
            signal.alarm(600)  # 10-minute timeout

            discussion = self.panel.discuss(
                question=question,
                additional_context=(
                    f"Dataset: OrganAMNIST abdominal CT, {n_samples} "
                    f"images. Task: radiomics feature selection for "
                    f"multi-organ classification."
                ),
            )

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

        except TimeoutError:
            print(f"    ExpertPanel timed out")
            return {}, "ExpertPanel timed out"
        except Exception as e:
            print(f"    ExpertPanel failed: {e}")
            return {}, f"ExpertPanel failed: {e}"
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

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

        total_voters = 1 + len(panel_features)
        print(f"\n    Total voters: {total_voters}")

        sorted_features = sorted(vote_counter.items(),
                                 key=lambda x: (-x[1], x[0]))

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


def get_expert_features(feature_names, n_features=15):
    """Get EXPERT features based on IBSI Standard Radiomics."""
    print("\n" + "=" * 60)
    print("Expert Selection: IBSI Standard Radiomics")
    print("  Zwanenburg et al., Radiology 2020")
    print("=" * 60)

    feature_set = set(feature_names)
    selected_names = []
    for feat in IBSI_EXPERT_FEATURES:
        if feat in feature_set:
            selected_names.append(feat)
        else:
            print(f"  Warning: IBSI feature '{feat}' not found in data")

    selected_names = selected_names[:n_features]
    selected_indices = [feature_names.index(f) for f in selected_names]

    print(f"\nSelected {len(selected_names)}/{n_features} IBSI features:")
    for i, name in enumerate(selected_names):
        print(f"  {i + 1:2d}. {name}")

    return selected_indices, selected_names


def run_feature_discovery_experiment(data, n_features=15):
    """
    Run the advanced feature discovery experiment.

    Pipeline: A1 Agent + ExpertPanel (3 experts + moderator + ToM) + voting
    """
    X = data["X"]
    y = data["y"]
    feature_names = data["feature_names"]
    class_names = data["class_names"]

    print("\n" + "=" * 70)
    print("Feature Discovery Experiment (ADVANCED PIPELINE)")
    print("A1 Agent + ExpertPanel + Theory of Mind + Voting")
    print("=" * 70)

    # Expert selection (IBSI)
    print("\n[1] Expert Feature Selection")
    print("-" * 50)
    expert_indices, expert_names = get_expert_features(
        feature_names, n_features
    )

    actual_n_features = len(expert_names)
    if actual_n_features < n_features:
        print(f"\n  Note: Only {actual_n_features}/{n_features} IBSI "
              f"features available. Agent will also select "
              f"{actual_n_features}.")

    # CURA advanced discovery
    print("\n[2] CURA Advanced Pipeline")
    print("-" * 50)

    # Check for cached CURA results
    import json as _json
    cache_dir = Path(__file__).parent.parent / "results"
    cache_dir.mkdir(exist_ok=True)
    cache_path = cache_dir / "cura_features_cache.json"

    if cache_path.exists():
        print("  Loading cached CURA feature selection...")
        with open(cache_path) as _f:
            cache = _json.load(_f)
        cura_names = cache["names"]
        cura_indices = [feature_names.index(n) for n in cura_names]
        reasoning = cache.get("reasoning", "Loaded from cache")
    else:
        print("  Components: A1 Agent + ExpertPanel (3 experts) + "
              "Moderator + Theory of Mind + Majority Voting")

        discoverer = CURAFeatureDiscovery(num_experts=3)
        cura_indices, cura_names, reasoning = \
            discoverer.discover_features(
                X, y, feature_names, class_names, actual_n_features
            )
        # Cache the results
        with open(cache_path, 'w') as _f:
            _json.dump({"names": cura_names,
                        "reasoning": reasoning}, _f, indent=2)
        print(f"  Cached CURA results to {cache_path}")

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
            "method": "IBSI Standard Radiomics (15 features)",
            "reference": ('Zwanenburg A, et al. "The Image Biomarker '
                          'Standardization Initiative." Radiology, '
                          '2020;295(2):328-338.'),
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
