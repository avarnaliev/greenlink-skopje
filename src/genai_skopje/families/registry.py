"""The providers of the families, in the order they are tried: the first that is on and recognises the question
answers it."""

from genai_skopje.families.provider import FamilyProvider


def providers() -> tuple[FamilyProvider, ...]:
    from genai_skopje.gtfs.provider import GtfsProvider  # here, so that the families and the GTFS code import freely
    from genai_skopje.trees.provider import TreesProvider
    from genai_skopje.ifcfam.provider import IfcProvider
    from genai_skopje.records.provider import RecordsProvider
    from genai_skopje.inventory.provider import InventoryProvider
    from genai_skopje.linked.provider import LinkedProvider
    from genai_skopje.georeg.provider import GeoregProvider
    from genai_skopje.pagedcat.provider import PagedcatProvider
    from genai_skopje.series.provider import SeriesProvider
    from genai_skopje.snapshots.provider import SnapshotsProvider
    from genai_skopje.geocat.provider import GeocatProvider
    from genai_skopje.codetables.provider import CodeTablesProvider
    from genai_skopje.designs.provider import DesignsProvider
    from genai_skopje.classgrid.provider import ClassGridProvider
    from genai_skopje.relstore.provider import RelstoreProvider
    from genai_skopje.elevation.provider import ElevationProvider
    from genai_skopje.articles.provider import ArticlesProvider
    from genai_skopje.tables.provider import TablesProvider
    # The more specific families first; tables, the most general, last.
    return (GtfsProvider(), TreesProvider(), IfcProvider(), RecordsProvider(), InventoryProvider(), LinkedProvider(),
            GeoregProvider(), PagedcatProvider(), SeriesProvider(), SnapshotsProvider(), GeocatProvider(),
            CodeTablesProvider(), DesignsProvider(), ClassGridProvider(), RelstoreProvider(), ElevationProvider(),
            ArticlesProvider(), TablesProvider())
