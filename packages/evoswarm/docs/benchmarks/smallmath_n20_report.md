# Upstream Legion `SmallMath` Paired Benchmark (`parallel` vs `team`)

- **Model:** `smolswarm-9b` (`reasoning_effort: off`, `4` agents/task, `agent_output_tokens: 16384`)
- **Sandbox:** Agent Substrate (gVisor sandboxes)

| Task | Mode | Trials | Passed | Mean Acc | Vote@4 | Pass@4 | Out Tokens | Agent Board Msgs | Wall s | rc |
| --- | --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `smallmath-0015` | `parallel` | 4 | 0 | 0.00 | False | False | 8,369 | 0 | 325.9 | `0` |
| `smallmath-0015` | `parallel-iter` | 5 | 0 | 0.00 | False | False | 13,416 | 0 | 688.5 | `0` |
| `smallmath-0015` | `team` | 5 | 0 | 0.00 | False | False | 20,582 | 14 | 567.5 | `0` |
| `smallmath-0030` | `parallel` | 4 | 4 | 1.00 | True | True | 8,033 | 0 | 128.3 | `0` |
| `smallmath-0030` | `parallel-iter` | 4 | 4 | 1.00 | True | True | 26,716 | 0 | 312.7 | `0` |
| `smallmath-0030` | `team` | 4 | 4 | 1.00 | True | True | 17,480 | 6 | 210.1 | `0` |
| `smallmath-0032` | `parallel` | 5 | 3 | 0.60 | True | True | 8,008 | 0 | 286.4 | `0` |
| `smallmath-0032` | `parallel-iter` | 5 | 4 | 0.80 | True | True | 23,237 | 0 | 361.2 | `0` |
| `smallmath-0032` | `team` | 5 | 3 | 0.60 | True | True | 11,284 | 4 | 250.7 | `0` |
| `smallmath-0036` | `parallel` | 4 | 0 | 0.00 | False | False | 17,131 | 0 | 437.9 | `0` |
| `smallmath-0036` | `parallel-iter` | 4 | 0 | 0.00 | False | False | 31,887 | 0 | 703.0 | `0` |
| `smallmath-0036` | `team` | 4 | 4 | 1.00 | True | True | 41,008 | 7 | 549.4 | `0` |
| `smallmath-0037` | `parallel` | 4 | 0 | 0.00 | False | False | 24,843 | 0 | 448.5 | `0` |
| `smallmath-0037` | `parallel-iter` | 4 | 1 | 0.25 | True | True | 53,800 | 0 | 583.3 | `0` |
| `smallmath-0037` | `team` | 4 | 0 | 0.00 | False | False | 50,812 | 3 | 585.0 | `0` |
| `smallmath-0039` | `parallel` | 4 | 0 | 0.00 | False | False | 21,298 | 0 | 452.1 | `0` |
| `smallmath-0039` | `parallel-iter` | 4 | 0 | 0.00 | False | False | 16,465 | 0 | 1205.3 | `124` |
| `smallmath-0039` | `team` | 4 | 0 | 0.00 | False | False | 26,861 | 4 | 641.0 | `0` |
| `smallmath-0047` | `parallel` | 4 | 0 | 0.00 | False | False | 8,397 | 0 | 331.8 | `0` |
| `smallmath-0047` | `parallel-iter` | 4 | 0 | 0.00 | False | False | 17,147 | 0 | 778.8 | `0` |
| `smallmath-0047` | `team` | 4 | 1 | 0.25 | True | True | 44,012 | 8 | 761.5 | `0` |
| `smallmath-0048` | `parallel` | 4 | 0 | 0.00 | False | False | 20,556 | 0 | 409.5 | `0` |
| `smallmath-0048` | `parallel-iter` | 4 | 3 | 0.75 | True | True | 55,176 | 0 | 579.7 | `0` |
| `smallmath-0048` | `team` | 4 | 2 | 0.50 | True | True | 46,520 | 4 | 658.2 | `0` |
| `smallmath-0050` | `parallel` | 4 | 0 | 0.00 | False | False | 14,069 | 0 | 329.3 | `0` |
| `smallmath-0050` | `parallel-iter` | 4 | 0 | 0.00 | False | False | 15,535 | 0 | 573.8 | `0` |
| `smallmath-0050` | `team` | 4 | 0 | 0.00 | False | False | 31,195 | 3 | 703.1 | `0` |
| `smallmath-0053` | `parallel` | 4 | 2 | 0.50 | True | True | 9,441 | 0 | 337.9 | `0` |
| `smallmath-0053` | `parallel-iter` | 4 | 3 | 0.75 | True | True | 19,320 | 0 | 569.5 | `0` |
| `smallmath-0053` | `team` | 4 | 3 | 0.75 | True | True | 31,571 | 3 | 623.9 | `0` |
| `smallmath-0056` | `parallel` | 4 | 0 | 0.00 | False | False | 16,763 | 0 | 388.2 | `0` |
| `smallmath-0056` | `parallel-iter` | 4 | 0 | 0.00 | False | False | 22,997 | 0 | 655.6 | `0` |
| `smallmath-0056` | `team` | 4 | 0 | 0.00 | False | False | 30,514 | 5 | 718.6 | `0` |
| `smallmath-0057` | `parallel` | 4 | 0 | 0.00 | False | False | 16,348 | 0 | 400.7 | `0` |
| `smallmath-0057` | `parallel-iter` | 4 | 3 | 0.75 | True | True | 37,897 | 0 | 615.0 | `0` |
| `smallmath-0057` | `team` | 4 | 0 | 0.00 | False | False | 51,741 | 2 | 645.8 | `0` |
| `smallmath-0061` | `parallel` | 4 | 0 | 0.00 | False | False | 10,050 | 0 | 335.8 | `0` |
| `smallmath-0061` | `parallel-iter` | 4 | 2 | 0.50 | True | True | 19,989 | 0 | 658.5 | `0` |
| `smallmath-0061` | `team` | 4 | 2 | 0.50 | True | True | 24,434 | 11 | 641.3 | `0` |
| `smallmath-0063` | `parallel` | 4 | 0 | 0.00 | False | False | 9,490 | 0 | 456.5 | `0` |
| `smallmath-0063` | `parallel-iter` | 4 | 0 | 0.00 | False | False | 7,427 | 0 | 1204.4 | `124` |
| `smallmath-0063` | `team` | 4 | 2 | 0.50 | True | True | 31,848 | 5 | 588.1 | `0` |
| `smallmath-0064` | `parallel` | 4 | 4 | 1.00 | True | True | 1,970 | 0 | 55.8 | `0` |
| `smallmath-0064` | `parallel-iter` | 4 | 4 | 1.00 | True | True | 5,454 | 0 | 80.2 | `0` |
| `smallmath-0064` | `team` | 4 | 4 | 1.00 | True | True | 5,194 | 4 | 164.6 | `0` |
| `smallmath-0104` | `parallel` | 4 | 0 | 0.00 | False | False | 8,312 | 0 | 452.5 | `0` |
| `smallmath-0104` | `parallel-iter` | 4 | 2 | 0.50 | True | True | 13,503 | 0 | 563.8 | `0` |
| `smallmath-0104` | `team` | 4 | 0 | 0.00 | False | False | 23,601 | 3 | 725.2 | `0` |
| `smallmath-0121` | `parallel` | 4 | 4 | 1.00 | True | True | 5,956 | 0 | 137.0 | `0` |
| `smallmath-0121` | `parallel-iter` | 4 | 4 | 1.00 | True | True | 14,615 | 0 | 167.0 | `0` |
| `smallmath-0121` | `team` | 4 | 4 | 1.00 | True | True | 10,202 | 4 | 190.6 | `0` |
| `smallmath-0124` | `parallel` | 4 | 1 | 0.25 | True | True | 20,315 | 0 | 420.1 | `0` |
| `smallmath-0124` | `parallel-iter` | 4 | 3 | 0.75 | True | True | 35,285 | 0 | 527.6 | `0` |
| `smallmath-0124` | `team` | 4 | 3 | 0.75 | True | True | 34,094 | 3 | 600.2 | `0` |
| `smallmath-0142` | `parallel` | 4 | 0 | 0.00 | False | False | 8,176 | 0 | 403.9 | `0` |
| `smallmath-0142` | `parallel-iter` | 4 | 0 | 0.00 | False | False | 46,593 | 0 | 617.0 | `0` |
| `smallmath-0142` | `team` | 4 | 0 | 0.00 | False | False | 38,867 | 10 | 765.3 | `0` |
| `smallmath-0154` | `parallel` | 4 | 3 | 0.75 | True | True | 9,585 | 0 | 320.4 | `0` |
| `smallmath-0154` | `parallel-iter` | 4 | 4 | 1.00 | True | True | 29,453 | 0 | 420.4 | `0` |
| `smallmath-0154` | `team` | 4 | 4 | 1.00 | True | True | 24,039 | 10 | 343.0 | `0` |

## Raw Trial Aggregates
- **`parallel`** (20 tasks, 81 trials): `S1` = **`21/81` (25.9%)**, `Vote@4` = **`7/20`**, `Pass@4` = **`7/20`**, in_tokens = `1,995,677`, out_tokens = `247,110`, agent_board_msgs = `0`
- **`parallel-iter`** (20 tasks, 82 trials): `S1-iter` = **`37/82` (45.1%)**, `Vote@4` = **`12/20`**, `Pass@4` = **`12/20`**, in_tokens = `7,659,368`, out_tokens = `505,912`, agent_board_msgs = `0`
- **`team`** (20 tasks, 82 trials): `Team@4` = **`36/82` (43.9%)**, `Vote@4` = **`12/20`**, `Pass@4` = **`12/20`**, in_tokens = `11,463,015`, out_tokens = `595,859`, agent_board_msgs = `113`

## Clean Per-Agent Aggregates (final trial per `agent-001..004`)
- **`parallel`** (20 tasks, 80 agents): `S1` = **`21/80` (26.2%)**, `Vote@4` = **`7/20`**, `Pass@4` = **`7/20`**, in_tokens = `1,995,677`, out_tokens = `247,110`, agent_board_msgs = `0`
- **`parallel-iter`** (20 tasks, 80 agents): `S1-iter` = **`37/80` (46.2%)**, `Vote@4` = **`12/20`**, `Pass@4` = **`12/20`**, in_tokens = `7,518,724`, out_tokens = `497,400`, agent_board_msgs = `0`
- **`team`** (20 tasks, 80 agents): `Team@4` = **`36/80` (45.0%)**, `Vote@4` = **`12/20`**, `Pass@4` = **`12/20`**, in_tokens = `11,463,015`, out_tokens = `595,859`, agent_board_msgs = `113`

## Paired Task Comparison: `team` vs `parallel` (`N=20` tasks)
- **Per-agent pass count:** `team > parallel` = **`8`**, `parallel > team` = **`0`**, `ties` = **`12`** (exact two-sided sign test `p = 0.0078`)
- **`Vote@4` McNemar exact two-sided:** discordant (`team_only=5`, `parallel_only=0`), `p = 0.0625`
- **`Pass@4` McNemar exact two-sided:** discordant (`team_only=5`, `parallel_only=0`), `p = 0.0625`

## Paired Task Comparison: `team` vs `parallel-iter` (`N=20` tasks)
- **Per-agent pass count:** `team > parallel-iter` = **`3`**, `parallel-iter > team` = **`5`**, `ties` = **`12`** (exact two-sided sign test `p = 0.7266`)
- **`Vote@4` McNemar exact two-sided:** discordant (`team_only=3`, `parallel-iter_only=3`), `p = 1.0000`
- **`Pass@4` McNemar exact two-sided:** discordant (`team_only=3`, `parallel-iter_only=3`), `p = 1.0000`
