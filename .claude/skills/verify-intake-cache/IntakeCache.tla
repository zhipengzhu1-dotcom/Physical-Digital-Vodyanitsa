---------------------------- MODULE IntakeCache ----------------------------
(* How `verify fast` decides to reuse build/intake/ or to rebuild it.

   Code this describes:
     src/rig2sim/verify/intake.py    intake_holds, _build_intake, _intake_inputs
     src/rig2sim/blender/intake.py   main (the order it writes its four files)

   One version stands for one content of everything _intake_inputs hashes:
   the StackPin, assets/MANIFEST.sha256, blender/intake.py and core/*.py.
   A run is one call of intake_holds. *)
EXTENDS Naturals, Sequences

CONSTANTS
    Runs,               \* the runs that can be in progress at once
    Versions,           \* the contents the inputs can have
    EditsDuringRuns,    \* TRUE: an input may change while a run is in progress
    UnlinkBeforeBuild   \* TRUE is the code. FALSE is the broken variant without
                        \* `INTAKE_INPUTS.unlink(missing_ok=True)` in _build_intake,
                        \* kept to show that the check can fail.

None == "none"

\* The files blender/intake.py main() writes, in the order it writes them.
Files == <<"skeleton.json", "mesh_statistics.json", "vertices.json", "bone_map.json">>
FileNames == {Files[i] : i \in 1..Len(Files)}

VARIABLES
    inputs,        \* the version the inputs have now
    recorded,      \* build/intake/inputs.sha256: the version it records, or None
    built,         \* built[f]: the version file f was built from, or None
    pc,            \* pc[r]: where run r is
    hashed,        \* hashed[r]: the version run r hashed
    blenderRead,   \* blenderRead[r]: the version Blender read for run r
    filesWritten   \* filesWritten[r]: how many files Blender has written for run r

vars == <<inputs, recorded, built, pc, hashed, blenderRead, filesWritten>>

Steps == {"idle", "hashed", "building", "launching", "writing", "reusing", "validating"}

TypeOK ==
    /\ inputs \in Versions
    /\ recorded \in Versions \cup {None}
    /\ built \in [FileNames -> Versions \cup {None}]
    /\ pc \in [Runs -> Steps]
    /\ hashed \in [Runs -> Versions \cup {None}]
    /\ blenderRead \in [Runs -> Versions \cup {None}]
    /\ filesWritten \in [Runs -> 0..Len(Files)]

Init ==
    /\ inputs \in Versions
    /\ recorded = None
    /\ built = [f \in FileNames |-> None]
    /\ pc = [r \in Runs |-> "idle"]
    /\ hashed = [r \in Runs |-> None]
    /\ blenderRead = [r \in Runs |-> None]
    /\ filesWritten = [r \in Runs |-> 0]

\* Run r stops. Its in-memory values are cleared. The files stay as they are.
Ends(r) ==
    /\ pc' = [pc EXCEPT ![r] = "idle"]
    /\ hashed' = [hashed EXCEPT ![r] = None]
    /\ blenderRead' = [blenderRead EXCEPT ![r] = None]
    /\ filesWritten' = [filesWritten EXCEPT ![r] = 0]

\* intake_holds: inputs = _intake_inputs(pin)
HashInputs(r) ==
    /\ pc[r] = "idle"
    /\ hashed' = [hashed EXCEPT ![r] = inputs]
    /\ pc' = [pc EXCEPT ![r] = "hashed"]
    /\ UNCHANGED <<inputs, recorded, built, blenderRead, filesWritten>>

\* intake_holds: INTAKE_INPUTS.exists() and INTAKE_INPUTS.read_text(...) == inputs
Reuse(r) ==
    /\ pc[r] = "hashed"
    /\ recorded = hashed[r]
    /\ pc' = [pc EXCEPT ![r] = "reusing"]
    /\ UNCHANGED <<inputs, recorded, built, hashed, blenderRead, filesWritten>>

\* intake_holds: the else branch, which calls _build_intake
StartBuild(r) ==
    /\ pc[r] = "hashed"
    /\ recorded # hashed[r]
    /\ pc' = [pc EXCEPT ![r] = "building"]
    /\ UNCHANGED <<inputs, recorded, built, hashed, blenderRead, filesWritten>>

\* _build_intake: INTAKE_INPUTS.unlink(missing_ok=True)
UnlinkRecord(r) ==
    /\ pc[r] = "building"
    /\ recorded' = IF UnlinkBeforeBuild THEN None ELSE recorded
    /\ pc' = [pc EXCEPT ![r] = "launching"]
    /\ UNCHANGED <<inputs, built, hashed, blenderRead, filesWritten>>

\* _build_intake: run_logged([blender, ...]). Blender imports the script and
\* core and loads the SourceAsset. The spec takes that as one read.
BlenderReads(r) ==
    /\ pc[r] = "launching"
    /\ blenderRead' = [blenderRead EXCEPT ![r] = inputs]
    /\ pc' = [pc EXCEPT ![r] = "writing"]
    /\ UNCHANGED <<inputs, recorded, built, hashed, filesWritten>>

\* blender/intake.py main(): one write_text for each file, in order
BlenderWrites(r) ==
    /\ pc[r] = "writing"
    /\ filesWritten[r] < Len(Files)
    /\ built' = [built EXCEPT ![Files[filesWritten[r] + 1]] = blenderRead[r]]
    /\ filesWritten' = [filesWritten EXCEPT ![r] = @ + 1]
    /\ UNCHANGED <<inputs, recorded, pc, hashed, blenderRead>>

\* intake_holds: INTAKE_INPUTS.write_text(inputs, ...), after Blender exited 0
RecordInputs(r) ==
    /\ pc[r] = "writing"
    /\ filesWritten[r] = Len(Files)
    /\ recorded' = hashed[r]
    /\ pc' = [pc EXCEPT ![r] = "validating"]
    /\ UNCHANGED <<inputs, built, hashed, blenderRead, filesWritten>>

\* intake_holds: read the files, validate them, write the report, return
Finish(r) ==
    /\ pc[r] \in {"reusing", "validating"}
    /\ Ends(r)
    /\ UNCHANGED <<inputs, recorded, built>>

\* The run is killed, or uv or Blender fails. Nothing more is written.
Dies(r) ==
    /\ pc[r] \in {"hashed", "building", "launching", "writing"}
    /\ Ends(r)
    /\ UNCHANGED <<inputs, recorded, built>>

\* Someone changes an input: the manifest, the StackPin, the script or core.
Edit(v) ==
    /\ v # inputs
    /\ EditsDuringRuns \/ \A r \in Runs: pc[r] = "idle"
    /\ inputs' = v
    /\ UNCHANGED <<recorded, built, pc, hashed, blenderRead, filesWritten>>

Next ==
    \/ \E r \in Runs: HashInputs(r)
    \/ \E r \in Runs: Reuse(r)
    \/ \E r \in Runs: StartBuild(r)
    \/ \E r \in Runs: UnlinkRecord(r)
    \/ \E r \in Runs: BlenderReads(r)
    \/ \E r \in Runs: BlenderWrites(r)
    \/ \E r \in Runs: RecordInputs(r)
    \/ \E r \in Runs: Finish(r)
    \/ \E r \in Runs: Dies(r)
    \/ \E v \in Versions: Edit(v)

Spec == Init /\ [][Next]_vars

\* The promise. When a run reuses build/intake/, every file in it was built
\* from the inputs that run hashed.
ReusedFilesAreCurrent ==
    \A r \in Runs: pc[r] = "reusing" => \A f \in FileNames: built[f] = hashed[r]

\* What keeps the promise. inputs.sha256 never names inputs that some file in
\* build/intake/ was not built from.
RecordDescribesFiles ==
    recorded # None => \A f \in FileNames: built[f] = recorded

=============================================================================
