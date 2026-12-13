"""Spark Core RDD execution for the CPU kernels."""

from contextlib import contextmanager
from pathlib import Path

from pyspark import SparkConf, SparkContext, StorageLevel

from .vq import Stats, partition, route


@contextmanager
def context(cores, events=None):
    conf = (
        SparkConf()
        .setAppName("TSVQ")
        .setMaster(f"local[{cores}]")
        .set("spark.ui.enabled", "false")
        .set("spark.ui.showConsoleProgress", "false")
        .set("spark.driver.bindAddress", "127.0.0.1")
        .set("spark.python.worker.reuse", "true")
    )
    if events:
        path = Path(events).resolve()
        path.mkdir(parents=True, exist_ok=True)
        conf.set("spark.eventLog.enabled", "true").set(
            "spark.eventLog.dir", path.as_uri()
        )
        conf.set("spark.eventLog.compress", "false")
    with SparkContext(conf=conf) as sc:
        sc.setLogLevel("ERROR")
        yield sc


def materialize(rdd):
    rdd.persist(StorageLevel.MEMORY_AND_DISK)
    rdd.count()
    return rdd


class Spark:
    """Borrow a cached base RDD. Only own routed RDDs and their broadcasts."""

    def __init__(self, base):
        self.base = self.current = base
        self.routing = []
        self.workers = set()

    def aggregate(self, centers, mode, parent=None):
        bc = self.current.context.broadcast(centers)
        try:
            stats = self.current.mapPartitions(
                lambda it: partition(it, bc.value, mode, parent)
            ).treeReduce(Stats.add)
            self.workers.update(stats.workers)
            return stats
        finally:
            bc.destroy()

    def advance(self, centers):
        bc = self.current.context.broadcast(centers)
        # Descendants may recompute ancestors on cache eviction.
        self.routing.append(bc)
        old = self.current
        self.current = materialize(old.map(lambda b: route(b, bc.value)))
        if old is not self.base:
            old.unpersist(blocking=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.current is not self.base:
            self.current.unpersist(blocking=True)
        for bc in self.routing:
            bc.destroy()
