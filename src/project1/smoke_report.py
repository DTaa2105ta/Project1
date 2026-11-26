from project1.analysis.smoke_report import (
    main,  # shim: `python -m project1.smoke_report` (moved, Refs #38)
)

if __name__ == "__main__":
    raise SystemExit(main())
