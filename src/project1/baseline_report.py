from project1.legacy.baseline_report import (
    main,  # shim: `python -m project1.baseline_report` (moved, Refs #38)
)

if __name__ == "__main__":
    raise SystemExit(main())
