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

    def __init__(self, base, *, fuse_moments=False):
        self.base = self.current = base
        self.fuse_moments = fuse_moments
        self.routing = []
        self.workers = set()

    def _reduce(self, rdd, bc, mode, parent=None):
        stats = rdd.mapPartitions(
            lambda it: partition(it, bc.value, mode, parent)
        ).treeReduce(Stats.add)
        self.workers.update(stats.workers)
        return stats

    def aggregate(self, centers, mode, parent=None):
        bc = self.current.context.broadcast(centers)
        try:
            return self._reduce(self.current, bc, mode, parent)
        finally:
            bc.destroy()

    def advance(self, centers):
        """Materialize the next layer and optionally return its parent moments."""
        old = self.current
        bc = old.context.broadcast(centers)
        routed = old.map(lambda batch: route(batch, bc.value))
        stats = None
        try:
            if self.fuse_moments:
                # The reduction visits every partition, filling the cache just as
                # count() would. Both routing and statistics use the same centers.
                routed.persist(StorageLevel.MEMORY_AND_DISK)
                stats = self._reduce(routed, bc, "moments")
            else:
                materialize(routed)
        except BaseException:
            routed.unpersist(blocking=True)
            bc.destroy()
            raise

        # Keep the old cache until the action succeeds and retain broadcasts
        # for lineage replay if Spark evicts a routed partition.
        self.current = routed
        self.routing.append(bc)
        if old is not self.base:
            old.unpersist(blocking=True)
        return stats

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.current is not self.base:
            self.current.unpersist(blocking=True)
        for bc in self.routing:
            bc.destroy()
