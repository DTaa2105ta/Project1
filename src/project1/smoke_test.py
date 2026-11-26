from project1.analysis.smoke_test import (
    main,  # shim: `python -m project1.smoke_test` (moved, Refs #38)
)

if __name__ == "__main__":
    raise SystemExit(main())
