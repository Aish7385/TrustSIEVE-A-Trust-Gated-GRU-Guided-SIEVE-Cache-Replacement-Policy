"""TrustSIEVE: a GRU popularity forecast with a learned trust gate, inside SIEVE (libCacheSim).

Importing this package is cheap: torch and libcachesim are only imported by the modules that need them
(model training, plugin, experiments), so the dashboard works on machines without them (e.g. Windows).
"""
