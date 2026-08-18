"""Seed the demo graph from data/seed_pollutant_disease.csv."""

from ehai.config import get_settings
from ehai.knowledge_graph import Neo4jKnowledgeGraph


def main() -> None:
    settings = get_settings()
    graph = Neo4jKnowledgeGraph(settings)
    try:
        graph.connect(verify=True)
        graph.ensure_schema()
        results = graph.seed_from_csv(settings.resolved_data_dir / "seed_pollutant_disease.csv")
        print(f"Seeded {len(results)} relations")
    finally:
        graph.close()


if __name__ == "__main__":
    main()
