from project1.analysis.mlflow_check import (
    main,  # shim: `python -m project1.mlflow_check` (moved, Refs #38)
)

if __name__ == "__main__":
    raise SystemExit(main())
