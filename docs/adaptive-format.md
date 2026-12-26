# The adaptive format, byte by byte

Back to the [README](../README.md). The code is [`adaptive_chebyshev.py`](../neural_geometry/adaptive_chebyshev.py): `encode` writes these bytes, `decode` reads them, `compress` chooses what to write. [`adaptive_field.hpp`](../cpp/adaptive_field.hpp) reads the format in C++ without Python. All numbers are little-endian.

## The field

The domain is the cube [-1, 1]³. An octree divides it. A node at depth `d` is a cube with half side `2^-d`, and a point inside has local coordinates `u, v, w` in [-1, 1]. Every node carries the polynomial

```text
p(u, v, w) = sum of c[i, j, k] · T_i(u) · T_j(v) · T_k(w)   over i + j + k <= D
```

with Chebyshev polynomials `T`. Degree 5 needs 56 coefficients and degree 8 needs 165. The field at a point is the polynomial of the leaf that contains it. Leaves are half open, so a point on a common face belongs to the leaf on its upper side. The field can jump at a face by about the size of the fitting error.

A child does not store its polynomial. It takes the parent's polynomial, rewritten in the child's coordinates, and stores the difference as integers `q`:

```text
c = (parent's polynomial on this child) + q · step · 2^(growth · d) · 2^-fine
```

`step` and `growth` hold for the whole file, `fine` (0 to 7) for one node. The root's parent is zero. Coefficients are built in float64 and rounded to float32 once at the end. Rewriting a polynomial for a child uses `T_k((t ± 1) / 2)` written in `T_0(t) ... T_k(t)`. These numbers are fractions with a power of two below the line, exact in float64 up to degree 12. Compute them exactly, for example with `2 t T_l = T_(l+1) + T_|l-1|`; a numerical solver changes the last bits of the result. To match the Python reader bit for bit, sum over the parent's coefficients in file order, without fused multiply-add.

## Layout

| Offset | Size | Content |
|---:|---:|---|
| 0 | 1 | magic number `0xAC` |
| 1 | 1 | degree `D`, 1 to 12 |
| 2 | 1 | number of rANS lanes, at least 1 |
| 3 | 1 | zero |
| 4 | 4 | `step`, float32 |
| 8 | 4 | `growth`, float32 |
| 12 | 4 | length `E` of the escape bytes |
| 16 | 4 | length `S` of the symbol stream |
| 20 | 4 | CRC-32 of everything except this field |
| 24 | ⌈C/8⌉ | one bit for each of the `C` contexts: does it occur? Highest bit first |
| | 3 per used context | symbol statistics |
| | `E` | escape bytes |
| | `S` | symbol stream |

`C = 12 · (D + 2) + 8`. The file has to end exactly there.

## Order of the values

Depth by depth, starting with the root, and for all nodes of a depth together:

1. `fine` of every node,
2. the coefficients of total degree 0 of every node, then those of total degree 1, and so on up to `D`. Within one degree, node by node, ordered by `(i, j, k)`,
3. one split flag per node, except at depth 10, which is the last.

The nodes of the next depth are the eight children of every node with flag 1, in order. The child number is `4 · x + 2 · y + z`, where each letter is 0 for the lower half and 1 for the upper half. The file ends after the first depth without a split.

## Contexts

Large coefficients tend to have large neighbours, so each symbol is coded with statistics chosen by what the reader already knows. A sum `a` of absolute values falls into one of 12 classes: the number of thresholds 1, 2, 3, 5, 8, 13, 21, 34, 60, 120 and 400 that are not above `a`.

- `own` is the sum of `|q|` over the lower degrees of the same node.
- `parent` is the complete sum of `|q|` of the parent, converted to the child's step: `min(sum << fine >> fine of the parent, 2^20)`. For the root it is `2^20` before the conversion.

| Symbol | Context number |
|---|---|
| split flag | `class(own)`, with `own` over all degrees |
| coefficient of degree 0 | `12 + class(parent)` |
| coefficient of degree `n > 0` | `12 · (1 + n) + class((parent + 3 · own) // 2)` |
| `fine` | `12 · (D + 2) + fine of the parent` |

## Statistics

Values from -31 to 31 are symbols of their own. A context stores three bytes `z`, `o`, `t`, from which both sides compute the frequencies of the 63 symbols with integers only. They add up to `2^14`:

```text
every symbol starts with 1;  rest = 2^14 - 63
first = rest · z >> 8;       rest = rest - first
for m = 1 ... 31:            share = rest · (o if m = 1 else t) >> 9
                             add share to +m and to -m;  rest = rest - 2 · share
add first + rest to 0
```

The symbols ±31 mean "31 or more". The excess follows in the escape bytes as a base-128 integer, low group first, with the high bit set on every byte except the last.

## Symbol stream

The ranges of a context's symbols follow each other without gaps from 0 to `2^14`, in the order -31, -30, ..., 31.

The stream is coded with range asymmetric numeral systems ([rANS](https://arxiv.org/abs/1311.2540)). It starts with one 32-bit state per lane. The rest consists of 16-bit words. Symbol `i` of each group in the list above (all `fine` values of a depth, one degree, all flags) uses lane `i mod lanes`:

```text
slot   = state mod 2^14
symbol = the one whose range [start, start + frequency) contains slot
state  = frequency · (state >> 14) + slot - start
if state < 2^16:  state = state · 2^16 + next word
```

At the end every state has to be `2^16`, and all words and escape bytes have to be used up.

## Damaged and hostile files

The Python reader raises `ValueError` for anything that breaks these rules. It also requires that

- `step` is above 0 and below 10^6, and `growth` lies between 0 and 8,
- at least one context is used, and no symbol needs a context that is not,
- every split flag is 0 or 1,
- an escape takes at most six bytes,
- every finished coefficient is finite as float32.

The checksum catches accidents. Against files made on purpose, the number of coefficients may not exceed 16 per byte of the file plus 4,095. This is checked before each depth is read, counting that depth and all above it, so memory and time stay bounded by the length of the input.
