import sys
from pathlib import Path

import pyarrow.dataset as ds
import pyarrow.parquet as pq

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
row_group_size = int(sys.argv[3]) if len(sys.argv)>3 else 100_000

scanner = ds.dataset(str(src)).scanner()
tbl = scanner.to_table()
pq.write_table(tbl, str(dst), compression="snappy", row_group_size=row_group_size)
print("done. rows=", tbl.num_rows)
