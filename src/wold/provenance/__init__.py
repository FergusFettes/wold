"""Tables of every rule and number, joined to the live code: `wold provenance`. `missing` lists what has no record. The walk itself is walk.py."""

from pathlib import Path

from .walk import READ, Book
from .walk import STATUSES as BASE_STATUSES

STATUSES = (*BASE_STATUSES, "fitted")

MODULES = ("physics.hillslope", "habitat", "engine.core", "engine.water", "engine.days", "engine.weather", "engine.storage", "engine.chemistry", "engine.site", "engine.held", "engine.gley", "engine.squares", "engine.storm", "engine.flood", "engine.params",
           "sources.ground", "sources.climate", "sources.records", "rivers", "gates", "rooting", "history.guard", "history.climate", "history.start", "history.peat", "history.sea", "history.grown", "history.coast", "history.drowned", "history.nation", "exchange", "finer", "rivernet", "settings",
           "engine.stream", "cut", "split", "grid", "card", "sources.terrain")
NO_RULES = {  # modules not walked, and why
    "cards": "keeps scores", "contract": "says what a living model and the ground hand over", "datasets": "names the axes of fields", "cli": "hands on what it is told", "licence": "sorts licences", "hub": "finds and fetches wold's own data", "release": "lays out files and draws the card's picture", "store": "writes and reads files",
    "sources": "finds and fetches files", "sources.rasters": "reads a window of a raster", "sources.fetching": "fetches files", "physics": "names only", "engine": "names only", "history": "names only", "provenance": "this", "provenance.walk": "this",
}
SOURCED = (("habitat", "PARAMS"), ("engine.params", "P"), ("engine.params", "CHEM"), ("rivers", "PARAMS"), ("gates", "PARAMS"))  # (value, source) by name in each
# Names, indices, paths and copies of recorded numbers.
NOT_RULES = {
    "habitat": {"PARAMS", "P", "NAMES", "WATER", "BANK", "FLOODPLAIN", "FLOOR", "LOWER", "MID", "UPPER", "STEEP", "PRESETS", "HEIGHTS", "BEDS", "FOLLOW", "WIDTH_RULES", "NODATA"},
    "engine.core": {"SOIL", "TABLE", "TABLE_SHAPES", "BANK", "FEEDBACK", "STORES", "INPUTS", "FLUXES", "GROUND"},
    "engine.water": {"CW", "T_SNOW", "T_RAIN", "DAY_SPREAD", "EASY", "MELT_RULES", "SNOW_RULES", "DAILY_SNOW_RULES"},
    "finer": {"BY_SQUARE"}, "history.drowned": {"UNITS", "UNITS_LAYER", "MATERIAL", "THICKNESS", "REST", "ALSO", "CLIMATE", "SET", "ICE_CLAY", "TILL", "SAND", "BARE", "BORROWED"}, "history.nation": {"FLOODPLAIN", "ARMS", "KEYS", "COMMANDS"},
    "rivernet": {"PIXEL_M", "ACROSS", "NORTH"},
    "engine.weather": {"ADDED"}, "engine.storage": {"STRUCTURE"}, "engine.site": {"TEXTURE_RULES", "PEAT_RULES", "DEPTH_RULES", "GLEY_RULES"},
    "engine.params": {"P", "VALUE", "CHEM"},
    "engine.chemistry": {"LAYERS", "STORES", "FLUXES", "LOW", "HIGH"},
    "sources.ground": {"SPMM", "SPMM_URL", "HUTTON", "HUTTON_URL", "SOIL_TEXTURE", "SOIL", "TILE_M", "VMD", "RIVERS", "RIVERS_URL", "NAMES", "NAMES_URL", "HYDROLAKES", "WATER", "WATER_NEEDS", "BEDROCK", "SUPERFICIAL",
                       "SUBSTRATE", "LEVELS", "DRIFT_UNITS", "ROCK_UNITS", "DEPTH_CLASS", "SDTM", "BDTICM", "DEPTH", "D8", "STEPS"},
    "engine.gley": {"FORMAT", "_STORE_FIELDS"}, "exchange": {"MEMORY", "GLEY_RULES"}, "sources.records": {"TERRACLIMATE", "VARIABLES", "FIRST_YEAR"},
    "rivers": {"PARAMS", "P", "BRITAIN", "WAITING", "USUAL_WAIT", "COASTS", "USUAL_COAST", "BEDS"}, "gates": {"PARAMS", "P", "STEPS"},
    "history.peat": {"RULES"}, "history.guard": {"BRITAIN"}, "history.climate": {"STEP", "DATA"}, "history.sea": {"DATA"}, "history.coast": {"FLOOR"}, "history.start": {"LINES_ACROSS", "LINES_M"},
    "engine.stream": {"PIXEL_M", "WEST", "NORTH", "ACROSS"}, "split": {"ROUTED"}, "grid": {"LATTICE_EXTENTS", "UTM_EXTENT"}, "card": {"PRIORS", "CLASS_KEYS"},
    "cut": {"ADAPTERS", "STATIC", "CLIMATE_FIELDS", "WATER_MODES", "FLOOD_RULES", "PRIOR", "HABITAT", "PARTS", "STREAMS", "MORE", "COASTS"}, "sources.terrain": {"LETTERS", "TERRAIN50", "GLO30", "EA", "ELEVATION", "NATIVE_M", "HOLDS_M"},
    "sources.climate": {"HADUK", "CHELSA", "DAYS", "MID_MONTH", "CLIMATE", "PERIOD", "EVAPORATION", "USUAL"},
}

BOOK = Book("wold", MODULES, Path(__file__).with_name("records.yaml"), SOURCED, NOT_RULES, statuses=STATUSES)
records, functions, module_tables, constants, missing, tables, write = BOOK.records, BOOK.functions, BOOK.module_tables, BOOK.constants, BOOK.missing, BOOK.tables, BOOK.write

__all__ = ["BOOK", "READ", "STATUSES", "Book", "constants", "functions", "missing", "module_tables", "records", "tables", "write"]
