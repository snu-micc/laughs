# The naming layer both packages share — which names exist, how a name changes
# between parent and child position, how an annotation is spelled. Re-exported
# here so every existing `from .patterns import ...` keeps working; the single
# source of truth is `laughs/common/fragments.py`.
from ..common.fragments import (  # noqa: F401
    CARBON_CHAIN_FRAGMENTS,
    CHILD_TO_PARENT,
    FOLD_WORDS,
    IMPLICIT_DOUBLE_BOND,
    IMPLICIT_TRIPLE_BOND,
    MULTI_PORT_FUNCTIONAL_GROUPS,
    PARENT_TO_CHILD,
    RING_FRAGMENTS,
    SYMMETRIC_LINKERS,
    TEMPLATE_CHARGED_FRAGMENTS,
    charge_token,
    get_fragment_type,
    strip_suffix,
    template_charged_atoms,
    to_child_name,
    to_parent_name,
)

# What stays here: the SMARTS that FIND a fragment inside a molecule. The
# decoder never needs these — it builds from templates instead.


FUNCTIONAL_GROUP_SMARTS = {
    # 6-membered rings (kekulized, monocyclic only - R1 ensures atoms belong to exactly one ring)
    "benzene"    : "[C;R1;r6]1=[C;R1;r6][C;R1;r6]=[C;R1;r6][C;R1;r6]=[C;R1;r6]1",
    "pyridine"     : "[N;R1;r6;+0]1=[C;R1;r6][C;R1;r6]=[C;R1;r6][C;R1;r6]=[C;R1;r6]1",
    "pyridinium"   : "[N;R1;r6;+1]1=[C;R1;r6][C;R1;r6]=[C;R1;r6][C;R1;r6]=[C;R1;r6]1",
    "pyrylium"     : "[O;R1;r6;+1]1=[C;R1;r6][C;R1;r6]=[C;R1;r6][C;R1;r6]=[C;R1;r6]1",
    "thiopyrylium" : "[S;R1;r6;+1]1=[C;R1;r6][C;R1;r6]=[C;R1;r6][C;R1;r6]=[C;R1;r6]1",
    "pyran"        : "[O;R1;r6]1[C;R1;r6]=[C;R1;r6][C;R1;r6]=[C;R1;r6][C;R1;r6]=1",
    
    # 5-membered rings (kekulized, monocyclic only - R1 ensures atoms belong to exactly one ring)
    "cyclopentadiene" : "[C;R1;r5]1=[C;R1;r5][C;R1;r5]=[C;R1;r5][C;R1;r5]1",
    "furan"      : "[O;R1;r5]1[C;R1;r5]=[C;R1;r5][C;R1;r5]=[C;R1;r5]1",
    "pyrrole"    : "[N;R1;r5]1[C;R1;r5]=[C;R1;r5][C;R1;r5]=[C;R1;r5]1",
    "thiophene"  : "[S;R1;r5]1[C;R1;r5]=[C;R1;r5][C;R1;r5]=[C;R1;r5]1",

    # Cycloalkanes (saturated, simple monocyclic carbon rings - atoms belong to exactly one ring)
    "cyclohexane"  : "[C;X4;R1;r6]1[C;X4;R1;r6][C;X4;R1;r6][C;X4;R1;r6][C;X4;R1;r6][C;X4;R1;r6]1",
    "cyclopentane" : "[C;X4;R1;r5]1[C;X4;R1;r5][C;X4;R1;r5][C;X4;R1;r5][C;X4;R1;r5]1",
    "cyclobutane"  : "[C;X4;R1;r4]1[C;X4;R1;r4][C;X4;R1;r4][C;X4;R1;r4]1",
    "cyclopropane" : "[C;X4;R1;r3]1[C;X4;R1;r3][C;X4;R1;r3]1",

    # Saturated heterocyclic rings
    "piperidine"   : "[N;X3;R1;r6]1[C;X4;R1;r6][C;X4;R1;r6][C;X4;R1;r6][C;X4;R1;r6][C;X4;R1;r6]1",
    "pyrrolidine"  : "[N;X3;R1;r5]1[C;X4;R1;r5][C;X4;R1;r5][C;X4;R1;r5][C;X4;R1;r5]1",
    "oxane"        : "[O;X2;R1;r6]1[C;X4;R1;r6][C;X4;R1;r6][C;X4;R1;r6][C;X4;R1;r6][C;X4;R1;r6]1",

    # Oxo/thioxo (=O or =S substituent)
    # oxo: every terminal =O except the acyclic ester, carboxylic acid, amide, carbonyl, sulfonyl and phosphoryl types
    # `+0` ensures we don't grab a charged oxide [O-]; that's handled by the `oxide` pattern.
    # `v2` enforces the actual chemistry of `oxo`: R=O has valence 2
    # via the double bond. Without this guard the same `[O;X1]` SMARTS
    # also matched R-[O] (monovalent O carrying a radical electron),
    # silently turning nitroxyl / phenoxyl / TEMPO-style oxyl groups
    # into doubled-bonded R=O on round-trip. The constraint just makes
    # the existing `oxo` definition explicit — name and meaning unchanged.
    # The last exclusion hands O2 to the element name `oxygen`: `oxo` is the
    # substituent =O of a ketone, not a molecule, and `oxo ( at O oxo )` also
    # had each half claiming a double bond to the other. Requiring the partner
    # to be terminal AND neutral keeps ozone's `=O` here — its central O is
    # two-connected and charged.
    "oxo"         : "[O;X1;v2;+0;!R;!$([O]=[C;!R]([O,S,N]));!$([O]=[C;X3;H0,H1,H2;!R]);!$([O]=[S;X4,X3;!R]);!$([O]=[P;X4;!R]);!$([O]=[O;D1;H0;+0])]",
    # Oxyl radical R-O• — monovalent terminal O carrying 1 unpaired
    # electron, single-bonded to R. Covers nitroxyl (TEMPO-type N-O•),
    # phenoxyl (Ar-O•), alkoxyl / hydroperoxyl etc.
    # ``H0`` keeps `[OH]` (hydroxyl radical, 1 explicit H + 1 unpaired
    # electron, no heavy neighbour) out of this match: the decoder
    # template rebuilds bare `[O]` with 0 H, silently dropping the H
    # — so a bare `[OH]` round-trips as `[O]` (a different species,
    # atomic O biradical). Without the H0 guard, an isolated `[OH]`
    # has `X1=1` (the H) and matches.
    "oxyl"        : "[O;X1;v1;+0;H0;!R]",
    # thioxo: every terminal =S except the acyclic thioester, thioamide, thiocarbonyl and thiophosphoryl types
    # `+0` excludes charged sulfide [S-] handled by the `sulfide` pattern.
    "thioxo"      : "[S;X1;+0;!R;!$([S]=[C;!R]([O,S,N]));!$([S]=[C;X3;H0,H1,H2;!R]);!$([S]=[P;X4;!R])]",
    # imido: every terminal =N except the acyclic imine (C=N), azo (N=N) and nitroso (N=O) types (Si=NR, P=NR etc. included)
    "imido"       : "[N;X2;!R;!$([N]=[C;!R]);!$([N]=[N;!R]);!$([N]=[O;!R])]",
    # nitrido: every terminal #N except acyclic cyano (C#N) (Si#N, P#N, B#N etc. included)
    #
    # `v3` is what makes the name mean what it says. `nitrido` is the
    # triple-bonded terminal N of coordination chemistry, and for a NEUTRAL
    # terminal N, X1 already implies that — valence 3 across one bond. It stops
    # implying it as soon as the atom is charged: azide's terminal N is X1 too,
    # but at -1 its valence is 2, so the bond is double and calling it nitrido
    # was wrong. Requiring valence 3 keeps the anionic ones out.
    #
    # Last exclusion: N2 belongs to the element name `nitrogen`, for the same
    # reason O2 belongs to `oxygen` — see `oxo`.
    "nitrido"     : "[N;X1;!R;!$([N]#[C;!R]);!$([N;!R]#[C]);!$([N]#[N;D1;H0;+0])]",
    # selenoxo: every terminal =Se except the acyclic selenoester, selenoamide, selenocarbonyl and selenophosphoryl types
    # `+0` excludes charged selenide [Se-] (e.g. SeCN-) where the Se is
    # singly bonded rather than =Se — without this the encoder emits
    # `selenoxo` (implies =Se) for N#C[Se-] and the decoder rebuilds
    # N#C=[Se-] (valence-5 C, invalid).
    "selenoxo"  : "[Se;X1;+0;!R;!$([Se]=[C;!R]([O,S,N]));!$([Se]=[C;X3;H0,H1,H2;!R]);!$([Se]=[P;X4;!R])]",


    # Carboxylic acid derivatives (core atoms must be non-ring, connection atoms can be in ring)
    "thioester"    : "[C;X3;!R](=[S;X1;!R])[O;X2;H0;!R]",
    "thiocarboxylic" : "[C;X3;!R](=[S;X1;!R])[O;X2;H1;!R]",
    "dithioester"  : "[C;X3;!R](=[S;X1;!R])[S;X2;H0;!R]",
    "ester"      : "[C;X3;!R](=[O;X1;!R])[O;X2;H0;!R]",
    "carboxylic" : "[C;X3;!R](=[O;X1;!R])[O;X2;H1;!R]",
    "carbonate"  : "[O;X2;!R][C;X3;!R](=[O;X1;!R])[O;X2;!R]",
    "carbamate"  : "[N;X3;!R][C;X3;!R](=[O;X1;!R])[O;X2;!R]",
    "thioformaldehyde" : "[C;X3;H2;!R]=[S;X1;!R]",  # H2C=S
    "thioaldehyde" : "[C;X3;H1;!R]=[S;X1;!R]",    # HC=S
    "thiocarbonyl" : "[C;X3;H0;!R]=[S;X1;!R]",    # RC=S (no H)
    "formaldehyde" : "[C;X3;H2;!R]=[O;X1;!R]",    # H2C=O
    "aldehyde"   : "[C;X3;H1;!R]=[O;X1;!R]",      # HC=O
    "carbonyl"   : "[C;X3;H0;!R]=[O;X1;!R]",      # RC=O (no H)

    "thioamide"  : "[C;X3;!R](=[S;X1;!R])[N;X3;!R]",
    "thiourea"   : "[N;X3;!R][C;X3;!R](=[S;X1;!R])[N;X3;!R]",
    "amide"      : "[C;X3;!R](=[O;X1;!R])[N;X3;!R]",
    "selenoamide" : "[C;X3;!R](=[Se;X1;!R])[N;X3;!R]",
    "urea"       : "[N;X3;!R][C;X3;!R](=[O;X1;!R])[N;X3;!R]",
    
    # Sulfur-containing groups (all atoms must be non-ring)
    "sulfonyl"   : "[S;X4;!R](=[O;X1;!R])(=[O;X1;!R])",
    "sulfonic"   : "[S;X4;!R](=[O;X1;!R])(=[O;X1;!R])[O;X2;H1;!R]",
    "sulfinyl"   : "[S;X3;!R](=[O;X1;!R])",
    # Phosphorus-containing groups
    "phosphonic" : "[P;X4;!R](=[O;X1;!R])([O;X2;!R])([O;X2;!R])",
    # One name for the whole PO4 skeleton, at every protonation state and with
    # or without esters. `X1,X2` on each single-bonded oxygen is what spans
    # them: X1 is a bare [O-], X2 is an -OH or an -OR.
    #
    # The name means the IUPAC species, PO4(3-), so the decoder template
    # builds all three of those oxygens as [O-] and anything else is stated
    # per atom. Measured over the corpus's 20,913 phosphate skeletons, those
    # oxygens are 55.0% esterified, 40.7% protonated and 4.3% bare anions, so
    # what the notation actually carries is:
    #
    #     [O-]P([O-])([O-])=O   phosphate
    #     OP(O)(O)=O            phosphate ( at O charge+0 ) threefold
    #     COP(=O)(O)O           phosphate ( at O1 methyl1 ) ( at O2 charge+0 )
    #                                     ( at O3 charge+0 )
    #
    # An esterified oxygen says nothing: taking a substituent already forces
    # it neutral, and the decoder applies that itself
    # (`_settle_template_charged_oxygens`).
    "phosphate"   : "[P;X4;!R](=[O;X1;!R])([O;X1,X2;!R])([O;X1,X2;!R])[O;X1,X2;!R]",
    "thiophosphoryl" : "[P;X4;!R](=[S;X1;!R])",  # P=S (like carbonyl for C=O)
    # `H0` ensures we don't match phosphorane-like centers carrying
    # explicit H (e.g. [PH2] in hypophosphorous acid O=[PH2]O). For those
    # the H count is part of the chemistry and would be silently dropped
    # if phosphoryl claimed the P=O.
    "phosphoryl" : "[P;X4;H0;!R](=[O;X1;!R])",   # P=O (no explicit H on P)
    "phosphorane" : "[P;X4;H0;+0;!R]",  # bare tetravalent NEUTRAL P center (no H — decoder template `P` cannot restore H)
    
    # ── Charged groups (anions / cations / zwitterions) ─────────
    # Anions
    "sulfonate"       : "[S;X4;!R](=[O;X1;!R])(=[O;X1;!R])[O;X1-;!R]",                              # -S(=O)(=O)[O-]
    "carboxylate"     : "[C;X3;!R](=[O;X1;!R])[O;X1-;!R]",                                          # -C(=O)[O-]
    "nitrate"         : "[O;X1-;!R][N;X3+;!R](=[O;X1;!R])=[O;X1;!R]",                               # -O-[N+](=O)=O
    # `oxido` / `sulfido` are the IUPAC substituent prefixes for -O(-) and
    # -S(-), and the `-o` ending matches how every other substituent is
    # spelled here (chloro, nitro, azido, hydroxy). They used to be called
    # `oxide` / `sulfide`, which are the FREE ions O(2-) and S(2-) — a
    # different species, a different charge, and not attached to anything.
    "oxido"           : "[O;D1;H0;-1;!R]",                                                           # R-[O-] alkoxide / phenolate
    "sulfido"         : "[S;D1;H0;-1;!R]",                                                           # R-[S-] thiolate
    # The free ions now get the names that mean them. Without these they fell
    # through to `smiles { [O] } ( at O charge-2 )`.
    "oxide"           : "[O;D0;H0;-2]",                                                              # [O-2]
    "sulfide"         : "[S;D0;H0;-2]",                                                              # [S-2]
    # Cations — ammonium variants (mirror the amine1/2/3 patterns; D = heavy-atom degree)
    # ammonium (no number) is the FREE [NH4+] counter ion (no heavy neighbors).
    "ammonium"        : "[N;D0;H4;+1]",                                                              # [NH4+] free
    "ammonium1"       : "[N;D1;H3;+1;!R]",                                                           # -[NH3+]
    "ammonium2"       : "[N;D2;H2;+1;!R;!$([N]=*)]",                                                 # -[NH2+]-
    "ammonium3"       : "[N;D3;H1;+1;!R;!$([N]=*)]",                                                 # >[NH+]- (exclude iminium)
    "ammonium4"       : "[N;D4;H0;+1;!R]",                                                           # >[N+]< (quaternary)
    # Iminium: charged C=N (analog of imine but cation)
    "iminium"         : "[C;X3;!R]=[N;D3;+1;!R]",                                                    # >C=[N+]<
    # Other onium cations
    # ``H0`` guards keep these patterns from matching the H-bearing
    # variants ``[OH+]<``, ``[SH+]<``, ``[PH+]<``, ``[IH+]-``: the
    # decoder templates rebuild a 0-H atom (`[O+]`/`[S+]`/`[P+]`/`[I+]`)
    # with all valence slots used by heavy substituents, so matching a
    # protonated form here silently drops the H during round-trip.
    "oxonium"         : "[O;X3+;H0;!R]",                                                             # -[O+]<
    "sulfonium"       : "[S;X3+;H0;!R]",                                                             # -[S+]<
    "phosphonium"     : "[P;X4+;H0;!R]",                                                             # -[P+]<
    "iodonium"        : "[I;X2+;H0;!R]",                                                             # -[I+]-
    "diazonium"       : "[N;X2+;!R]#[N;X1;!R]",                                                      # -[N+]#N
    # Zwitterions
    # The N3 unit as it appears in a compound: HN3 standing alone, or -N3 on
    # something. `azide` is the parent name and `azido` the child form (see
    # PARENT_TO_CHILD), which is the IUPAC pair — methyl AZIDE, AZIDO-benzene
    # — and lets both share one template, the way every other parent/child
    # pair in this table does.
    "azide"           : "[N;X2;!R]=[N;X2+;!R]=[N;X1-;!R]",                                            # HN3 / -N=[N+]=[N-]
    # The free anion N3- is a different species, so it gets its own name, the
    # way every other polyatomic ion here does (carboxylate, sulfonate,
    # nitrate). Its first N is terminal and anionic where the
    # compound's spends that valence on a bond, so the two cannot share a
    # template.
    #
    # It used to match nothing at all and came apart into a raw
    # `smiles { [N] }` plus two `nitrido`s — doubly wrong, since `nitrido` is a
    # TRIPLE-bonded terminal N and azide's are double-bonded.
    "azide_ion"       : "[N;X1-;!R]=[N;X2+;!R]=[N;X1-;!R]",                                          # [N-]=[N+]=[N-]
    "diazo"           : "[C;X3;!R]=[N;X2+;!R]=[N;X1-;!R]",                                           # >C=[N+]=[N-]

    # ── Counter ions (single-molecule, D0 = no heavy neighbors) ──
    # Tier 1
    "chloride"            : "[Cl;D0;-1]",                                                            # [Cl-]
    "bromide"             : "[Br;D0;-1]",                                                            # [Br-]
    "hexafluorophosphate" : "[P;-1](-[F;X1])(-[F;X1])(-[F;X1])(-[F;X1])(-[F;X1])-[F;X1]",            # [PF6]-
    "tetrafluoroborate"   : "[B;-1](-[F;X1])(-[F;X1])(-[F;X1])-[F;X1]",                              # [BF4]-
    "triflate"            : "[O;X1;-1]-[S;X4;!R](=[O;X1])(=[O;X1])-[C;X4;!R](-[F;X1])(-[F;X1])-[F;X1]",  # CF3SO3-
    # Tier 2
    "iodide"              : "[I;D0;-1]",                                                             # [I-]
    "fluoride"            : "[F;D0;-1]",                                                             # [F-]
    "hydroxide"           : "[O;D0;H1;-1]",                                                          # [OH-]
    # `#1`, not `H`: inside SMARTS brackets a bare `H` is the hydrogen-COUNT
    # primitive rather than the element, so the old `[H;D0;+1]` matched
    # nothing at all and `[H+]` fell through to raw SMILES.
    #
    # The leading `0` is isotope-unspecified. A proton is protium's nucleus;
    # `[2H+]` is a deuteron and belongs to `deuterium`, which carries its
    # charge as an annotation rather than being renamed after the wrong
    # nuclide.
    "proton"              : "[0#1;D0;+1]",                                                           # [H+]
    "hydride"             : "[0#1;D0;-1]",                                                           # [H-]

    # ── Metals, named by element ─────────────────────────────────
    # One name per metallic element, matching the atom in ANY bonding or
    # charge state: `[Mg]` covers the free ion [Mg+2], the Grignard carbon-
    # bound Mg, and a coordinated Mg alike. Everything that distinguishes
    # those cases is already expressed elsewhere in LAUGHS — bonds by the
    # `at`/`via` clauses, oxidation state by the `charge<±N>` annotation:
    #
    #     [Mg+2].[Cl-].[Cl-]  ->  magnesium ( at Mg charge+2 ).chloride.chloride
    #     C[Mg]Br             ->  magnesium ( at Mg bromo ) ( at Mg methyl1 )
    #
    # So these names are deliberately NOT in `_CHARGE_IMPLICIT_FRAGMENTS`:
    # naming the element says nothing about its oxidation state, and for the
    # variable-valence metals (Fe(II)/Fe(III), Cu(I)/Cu(II), …) it could not.
    # This replaces the earlier `[Na;D0;+1]`-style entries, which named only
    # the fully dissociated ion and left every bonded metal on raw SMILES.
    "lithium"    : "[Li;!R;H0]",   "sodium"     : "[Na;!R;H0]",   "potassium"  : "[K;!R;H0]",
    "rubidium"   : "[Rb;!R;H0]",   "cesium"     : "[Cs;!R;H0]",   "francium"   : "[Fr;!R;H0]",
    "beryllium"  : "[Be;!R;H0]",   "magnesium"  : "[Mg;!R;H0]",   "calcium"    : "[Ca;!R;H0]",
    "strontium"  : "[Sr;!R;H0]",   "barium"     : "[Ba;!R;H0]",   "radium"     : "[Ra;!R;H0]",
    "scandium"   : "[Sc;!R;H0]",   "titanium"   : "[Ti;!R;H0]",   "vanadium"   : "[V;!R;H0]",
    "chromium"   : "[Cr;!R;H0]",   "manganese"  : "[Mn;!R;H0]",   "iron"       : "[Fe;!R;H0]",
    "cobalt"     : "[Co;!R;H0]",   "nickel"     : "[Ni;!R;H0]",   "copper"     : "[Cu;!R;H0]",
    "zinc"       : "[Zn;!R;H0]",
    "yttrium"    : "[Y;!R;H0]",    "zirconium"  : "[Zr;!R;H0]",   "niobium"    : "[Nb;!R;H0]",
    "molybdenum" : "[Mo;!R;H0]",   "technetium" : "[Tc;!R;H0]",   "ruthenium"  : "[Ru;!R;H0]",
    "rhodium"    : "[Rh;!R;H0]",   "palladium"  : "[Pd;!R;H0]",   "silver"     : "[Ag;!R;H0]",
    "cadmium"    : "[Cd;!R;H0]",
    "hafnium"    : "[Hf;!R;H0]",   "tantalum"   : "[Ta;!R;H0]",   "tungsten"   : "[W;!R;H0]",
    "rhenium"    : "[Re;!R;H0]",   "osmium"     : "[Os;!R;H0]",   "iridium"    : "[Ir;!R;H0]",
    "platinum"   : "[Pt;!R;H0]",   "gold"       : "[Au;!R;H0]",   "mercury"    : "[Hg;!R;H0]",
    "aluminium"  : "[Al;!R;H0]",   "gallium"    : "[Ga;!R;H0]",   "indium"     : "[In;!R;H0]",
    "tin"        : "[Sn;!R;H0]",   "thallium"   : "[Tl;!R;H0]",   "lead"       : "[Pb;!R;H0]",
    "bismuth"    : "[Bi;!R;H0]",   "antimony"   : "[Sb;!R;H0]",
    # Lanthanides, full series — leaving holes in a periodic-table row makes
    # the naming rule ("every metal has an element name") untrue for reasons a
    # reader cannot infer.
    "lanthanum"  : "[La;!R;H0]",   "cerium"       : "[Ce;!R;H0]",  "praseodymium": "[Pr;!R;H0]",
    "neodymium"  : "[Nd;!R;H0]",   "promethium"   : "[Pm;!R;H0]",  "samarium"    : "[Sm;!R;H0]",
    "europium"   : "[Eu;!R;H0]",   "gadolinium"   : "[Gd;!R;H0]",  "terbium"     : "[Tb;!R;H0]",
    "dysprosium" : "[Dy;!R;H0]",   "holmium"      : "[Ho;!R;H0]",  "erbium"      : "[Er;!R;H0]",
    "thulium"    : "[Tm;!R;H0]",   "ytterbium"    : "[Yb;!R;H0]",  "lutetium"    : "[Lu;!R;H0]",

    # ── Non-metals, named by element — BARE ATOMS ONLY ───────────
    # `[C;D0;H0;+0]` is a carbon atom standing alone as its own component:
    # no neighbours, no hydrogens. Nothing else in LAUGHS can describe it —
    # `methane` is CH4, `methyl1` is a CH3 with an attachment — so before
    # these names a lone `[C]` was silently rebuilt as methane, and every
    # other bare non-metal escaped through `smiles { ... }`.
    #
    # Unlike the metals above, these are deliberately restricted to the bare
    # atom rather than matching the element in any bonding state. A metal's
    # bonding has no LAUGHS vocabulary, so `magnesium` has to cover every Mg.
    # A bonded non-metal is exactly what the rest of this table is about
    # (`hydroxy`, `amino2`, `thioether`, …), so a general `oxygen` name would
    # compete with all of it. Isolation is what makes the element name the
    # only thing left to say.
    #
    # `+0` keeps them off the charged counter-ions, which already have their
    # own names one block up: `[Cl-]` stays `chloride`, not
    # `chlorine ( at Cl charge-1 )`.
    #  = isotope unspecified, so a lone [2H] / [3H] is left to the
    #  /  names rather than being spelled out as a
    # hydrogen carrying mass2 / mass3.
    # No degree qualifier, so the two atoms of H2 get named too —
    # `hydrogen ( at H hydrogen )`. Nothing else is affected: RDKit folds an
    # explicit H into its heavy neighbour (`[H]C` -> `C`, `[H][Na]` ->
    # `[NaH]`, `[H][B-]([H])([H])[H]` -> `[BH4-]`), so the only plain H atoms
    # that survive parsing are a lone one and the two in H2. The leading `0`
    # is isotope-unspecified, leaving `[2H]` / `[3H]` to `deuterium` /
    # `tritium`.
    "hydrogen"   : "[0#1;+0]",
    "boron"      : "[B;D0;H0;+0]",   "carbon"     : "[C;D0;H0;+0]",
    "nitrogen"   : ["[N;D0;H0;+0]", "[N;D1;H0;+0;$([N]#[N;D1;H0;+0])]"],
    "oxygen"     : ["[O;D0;H0;+0]", "[O;D1;H0;+0;$([O]=[O;D1;H0;+0])]"],
    "fluorine"   : ["[F;D0;H0;+0]", "[F;D1;+0;$([F][F;D1;+0])]"],
    "silicon"    : "[Si;D0;H0;+0]",
    "phosphorus" : "[P;D0;H0;+0]",   "sulfur"     : "[S;D0;H0;+0]",
    "chlorine"   : ["[Cl;D0;H0;+0]", "[Cl;D1;+0;$([Cl][Cl;D1;+0])]"],
    "germanium"  : "[Ge;D0;H0;+0]",
    "arsenic"    : "[As;D0;H0;+0]",  "selenium"   : "[Se;D0;H0;+0]",
    "bromine"    : ["[Br;D0;H0;+0]", "[Br;D1;+0;$([Br][Br;D1;+0])]"],
    "tellurium"  : "[Te;D0;H0;+0]",  "polonium"   : "[Po;D0;H0;+0]",
    "iodine"     : ["[I;D0;H0;+0]", "[I;D1;+0;$([I][I;D1;+0])]"],
    # Astatine takes the bare form only. The second pattern its lighter
    # halogen siblings carry is the diatomic element (`[I][I]`); At2 has
    # never been observed, so a pattern for it would match nothing.
    "astatine"   : "[At;D0;H0;+0]",
    # Noble gases. They are bare atoms by definition, so the D0 form is the
    # only form they ever take.
    "helium"     : "[He;D0;H0;+0]",  "neon"       : "[Ne;D0;H0;+0]",
    "argon"      : "[Ar;D0;H0;+0]",  "krypton"    : "[Kr;D0;H0;+0]",
    "xenon"      : "[Xe;D0;H0;+0]",  "radon"      : "[Rn;D0;H0;+0]",

    # Nitrogen-containing groups
    # Neutral nitro zwitterion: R-[N+](=O)[O-]
    "nitro"        : "[N;X3+;!R](=[O;X1;!R])[O;X1-,$([O;X2;H1]);!R]",
    # Protonated nitro: R-[N+](=O)(OH), the conjugate acid of nitro. Without
    # an explicit pattern this was mis-split into nitroso + hydroxy +
    # charge+1, and the decoder rebuilt a neutral R-N(=O)(OH) with N valence 5
    # (invalid SMILES).
    #
    # Nitroso is strictly R-N=O: N has exactly 2 connections (R and =O)
    # and no formal charge. The X2 / +0 guards keep the protonated-nitro
    # form above from being mis-matched here.
    "nitroso"    : "[N;X2;+0;!R]=[O;X1;!R]",
    "cyano"      : "[C;X2;!R]#[N;X1;!R]",
    'isocyano'    : "[N;X2;!R]#[C;X1;!R]",
    "imine"      : "[C;X3;!R]=[N;X2;!R]",
    "carbodiimide" : "[N;!R]=[C;X2;!R]=[N;!R]",
    "isocyanate"   : "[N;!R]=[C;X2;!R]=[O;!R]",
    "ketenimine" : "[N;!R]=[C;X2;!R]",
    # Ketene chemistry is R2C=C=O — a cumulene with one C and one O at
    # the ends. The previous `[O]=[C;X2]` over-matched CO2 (O=C=O), which
    # decoded to the invalid `C=O=O`. Require the central C to also be
    # double-bonded to ANOTHER carbon to restrict to true ketenes.
    "ketene"     : "[O;X1;!R]=[C;X2;!R]=[C;!R]",
    # Carbon dioxide as its own one-atom-name fragment so it doesn't get
    # split into ketene + oxo.
    "carbon_dioxide" : "[O;X1;!R]=[C;X2;!R]=[O;X1;!R]",
    "azo"        : "[N;X2;!R]=[N;X2;!R]",
    "hydrazono"  : "[N;X2;!R][N;X3;!R;!$([N]=*)]",
    # !D3 excludes branched case: -N(R)(R')-NH₂ where both ports land on same N
    "hydrazino"  : "[N;X3;!D3;!R;!$([N]=*)][N;X3;!D3;!R;!$([N]=*)]",
    "peroxy"     : "[O;X2;!R][O;X2;!R]",
    "disulfide"  : "[S;X2;!R][S;X2;!R]",
    "hydroxyimino" : "[N;X2;!R][O;X2;!R]",
    "hydroxyamino" : "[N;X3;!R;!$([N]=*)][O;X2;!R]",

    # Simple heteroatom groups (must be non-ring, all single bonds)
    "ether"      : "[O;X2;H0;!R]",
    "thioether"  : "[S;X2;H0;!R]",
    # amino: only match when all bonds are single (no double/triple bonds)
    "amino1"     : "[N;X3;H2;!R;!$([N]=*)]",
    "amino2"     : "[N;X3;H1;!R;!$([N]=*);!$(N-C=O)]",
    "amino3"     : "[N;X3;H0;!R;!$([N]=*);!$(N-C=O)]",
    "hydroxy"    : "[O;X2;H1;!R]",
    "thiol"      : "[S;X2;H1;!R]",

    "fluoro"     : "[F;X1]",
    "chloro"     : "[Cl;X1]",
    "bromo"      : "[Br;X1]",
    "iodo"       : "[I;X1]",
    # Isotope-labelled hydrogens (mass 2/3). Named so the writer never falls
    # back to spelling them out as a plain hydrogen carrying `mass2`/`mass3`.
    #
    # No degree or charge qualifier: the name applies to the nuclide, not to
    # how it is bonded. With `D1;!R` they covered only the ordinary
    # substituent -D, so the lone atom `[2H]` came out as
    # `hydrogen ( at H mass2 )` and the charged `[2H+]` / `[2H-]` fell all the
    # way through to `smiles { [H] } ( at H mass2 charge+1 )` — three ways of
    # writing the same nuclide depending on its surroundings. The `!R` was
    # never doing anything either: hydrogen cannot be a ring atom.
    "deuterium"         : "[2#1]",           # D, bonded or not, charged or not
    "tritium"           : "[3#1]",           # T, likewise
    # Small molecules
    # `hydrogen` / `oxygen` / `nitrogen` used to name the diatomics H2 / O2 /
    # N2 here. They now name the ELEMENTS instead (see the bare-atom block
    # below), which is what those words mean everywhere else in the table —
    # `magnesium` is an Mg atom, not Mg2. The diatomics keep round-tripping
    # through the composed / raw-SMILES paths that already handle F2, Cl2,
    # Br2 and I2, none of which ever had a name of their own.
    "sulfur_trioxide"   : "[S;X3;!R](=[O;X1;!R])(=[O;X1;!R])=[O;X1;!R]",  # SO3
    # Boron (trivalent, X3)
    "boron1"     : "[B;X3;H2;!R]",  # -BH2
    "boron2"     : "[B;X3;H1;!R]",  # -BH-
    "boron3"     : "[B;X3;H0;!R]",  # >B<
    # Single-atom molecules (only H attached)
    "methane"    : "[C;X4;H4;!R]",  # CH4
    "ammonia"    : "[N;X3;H3;!R]",  # NH3
    "water"      : "[O;X2;H2;!R]",  # H2O
    # `sulfane` is the IUPAC parent hydride name for H2S, and a single word —
    # which is what this row of the table already speaks: methane, ammonia,
    # water, borane, phosphine. The former `hydrogen_sulfide` was the only
    # two-word name here, spelled with an underscore because LAUGHS has no
    # room for a space in a fragment name.
    "sulfane"    : "[S;X2;H2;!R]",  # H2S
    # Hetero-templates are H0-restricted on purpose: the decoder template
    # is bare ``[P]`` / ``[Si]`` (0 explicit H, NoImplicit=True), so a Si or P
    # carrying explicit hydrogens would lose them on round-trip. Atoms with
    # H>0 fall through to raw SMILES instead.
    "phosphine"  : "[P;X3;H0;!R]",  # PR3 only
    "silane"     : "[Si;X4;H0;!R]",  # SiR4 only
    "borane"     : "[B;X3;H3;!R]",  # BH3
    "tert-butyl" : "[CH3;!R][C;X4;H0;!R;!$([C]([C;X4])([C;X4])([C;X4])[C;X4])]([CH3;!R])([CH3;!R])",
    "iso-propyl" : "[CH3;!R][CH;X4;!R;!$([CH]([C;X4])([C;X4])[C;X4])]([CH3;!R])",
    "decyl"      : "[C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    "nonyl"      : "[C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    "octyl"      : "[C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    "heptyl"     : "[C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    # Unsaturated chains. A value may be a LIST of SMARTS: one per position of
    # the double / triple bond, all matching the SAME fragment name. The
    # position is not part of the name because the writer re-expresses it as
    # an internal-bond clause (`( at C3 - C4 double )`) computed from the
    # fragment's own IUPAC-ordered locants — which need not agree with the
    # index a pattern happened to match at.
    #
    # Alkenes used to spend a separate key per position (`dec2enyl`,
    # `hex3enyl`, …) that `strip_suffix` erased again downstream, while
    # alkynes had only the terminal pattern — so an internal triple bond was
    # split into a terminal alkyne plus a separate alkyl substituent
    # (`CCC#CCC` -> `butyne … ( at C1 ethyl )`). Both families now list their
    # positions here and encode identically:
    #     CCC#CCC -> hexyne ( at C3 - C4 triple )
    #     CCC=CCC -> hexene ( at C3 - C4 double )
    # Positions run 1..n//2; beyond that they are the mirror image.
    "decenyl"    : [
        "[C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    ],
    "decynyl"    : [
        "[C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    ],
    "nonenyl"    : [
        "[C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    ],
    "nonynyl"    : [
        "[C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    ],
    "octenyl"    : [
        "[C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    ],
    "octynyl"    : [
        "[C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    ],
    "heptenyl"   : [
        "[C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    ],
    "heptynyl"   : [
        "[C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    ],
    "hexenyl"    : [
        "[C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R]",
    ],
    "hexynyl"    : [
        "[C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R]",
    ],
    "hexyl"      : "[C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    "pentenyl"   : [
        "[C;!R]=[C;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]=[C;!R][C;X4;!R][C;X4;!R]",
    ],
    "pentynyl"   : [
        "[C;!R]#[C;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]#[C;!R][C;X4;!R][C;X4;!R]",
    ],
    "pentyl"     : "[C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    "butenyl"    : [
        "[C;!R]=[C;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]=[C;!R][C;X4;!R]",
    ],
    "butynyl"    : [
        "[C;!R]#[C;!R][C;X4;!R][C;X4;!R]",
        "[C;X4;!R][C;!R]#[C;!R][C;X4;!R]",
    ],
    "butyl"      : "[C;X4;!R][C;X4;!R][C;X4;!R][C;X4;!R]",
    "propenyl"   : "[C;!R]=[C;!R][C;X4;!R]",
    "propynyl"   : "[C;!R]#[C;!R][C;X4;!R]",
    "propyl"     : "[C;X4;!R][C;X4;!R][C;X4;!R]",
    "allenyl"    : "[C;!R]=[C;X2;!R]=[C;!R]",
    "ethenylidene" : "[C;!R]=[C;X2;!R;$([C]=[C;R])]",
    "ethenyl"    : "[C;!R]=[C;!R]",
    "ethynyl"    : "[C;!R]#[C;!R]",
    "ethyl"      : "[C;X4;!R][C;X4;!R]",
    "methyl1"    : "[C;X4;H3;!R]",
    "methyl2"    : "[C;X4;H2;!R]",
    "methyl3"    : "[C;X4;H1;!R]",
    "methyl4"    : "[C;X4;H0;!R]",
    # Methylidene: NEUTRAL sp2 carbon with a double bond (=CH2, =CHR, =CR2).
    # Excludes C=O, C=N, C=S which are handled by other patterns.
    #
    # The series is indexed like `methyl<N>` above — N is the number of heavy
    # attachments — and named after the IUPAC name of its N=1 member, again
    # like `methyl<N>`:
    #
    #     methyl1      CH3-   1 attachment    IUPAC `methyl`
    #     methylidene1 =CH2   1 attachment    IUPAC `methylidene`
    #
    # N>1 has no single-carbon IUPAC name in either series (`methyl2` is
    # IUPAC's `methanediyl`), so the number is what marks those as LAUGHS
    # extensions. This used to be spelled `methylene<N>`, which is IUPAC's
    # name for -CH2- — that is, for `methyl2`, the entry three lines up. The
    # word was naming the wrong row of this very table.
    #
    # The `+0` constraint on methylidene3 reserves the trivalent sp2 carbon
    # name for true vinylidene-like (=C<) geometry; charged trivalent sp2
    # carbons ([C+]/[C-] amidinium, triarylmethyl carbocation, …) match
    # `methane3` below — calling those "methylidene" is chemically misleading
    # (no =CH/=CH2 group) and also confused the decoder's `_DOUBLE_BOND_GROUPS`
    # auto-double-bond logic that fires on the `methylidene` base name.
    # `v4` plays the same role for the neutral radicals. X3 counts heavy
    # neighbours plus hydrogens and so cannot tell =CH2 (one double bond,
    # v4) from •CH2-R (one single bond and an open valence slot, v3); only
    # the valence sum separates them. Without it a carbon radical was named
    # `methylidene`, which is chemically wrong — a radical is not an
    # alkylidene — and then triggered the decoder's `_DOUBLE_BOND_GROUPS`
    # rule, which double-bonds a `methylidene` child to its parent and turned
    # benzyl radical into an over-valent ring.
    "methylidene1" : "[C;X3;H2;v4;!R]",
    "methylidene2" : "[C;X3;H1;v4;!R;!$([C]=O);!$([C]=N);!$([C]=S)]",
    "methylidene3" : "[C;X3;H0;v4;+0;!R;!$([C]=O);!$([C]=N);!$([C]=S)]",
    # Charged trivalent sp2 carbon: [C+] (carbocation, e.g. amidinium central
    # C of `N[C+](N)Ar`) or [C-] (carbanion). Three substituents, no H, all
    # single bonds — the formal charge supplies the missing valence.
    "methane3"   : "[C;X3;H0;!+0;!R;!$([C]=O);!$([C]=N);!$([C]=S)]",
}

RING_SMARTS_PATTERNS = {
    name: smarts for name, smarts in FUNCTIONAL_GROUP_SMARTS.items()
    if name in RING_FRAGMENTS
}
