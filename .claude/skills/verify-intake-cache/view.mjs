// The words /statechart shows for IntakeCache.tla. There is one region for build/intake/ and
// one for each run.

const disk = (v) => {
  const files = Object.values(v.built);
  if (v.recorded !== "none") {
    if (!files.every((built) => built === v.recorded)) return "Record names inputs the files were not built from";
    return v.recorded === v.inputs ? "Built from the inputs as they are, recorded" : "Built from earlier inputs, recorded";
  }
  return files.every((built) => built === "none") ? "Nothing built" : "Files without a record";
};

const phases = {
  idle: "Not running",
  hashed: "Inputs hashed",
  building: "Rebuild decided",
  launching: "Blender starting",
  writing: "Blender writing files",
  reusing: "Reusing the files",
  validating: "Validating a fresh build",
};

export const title = "verify fast: reuse build/intake/ or rebuild it";

export const state = (v) => {
  const regions = { "build/intake/": disk(v) };
  for (const [run, pc] of Object.entries(v.pc)) regions[`verify fast ${run}`] = phases[pc];
  return regions;
};

const steps = {
  HashInputs: "verify fast hashes the inputs",
  Reuse: "the record equals the hash",
  StartBuild: "the record is missing or differs",
  UnlinkRecord: "the record is deleted, if there is one",
  BlenderReads: "Blender reads the inputs",
  BlenderWrites: "Blender writes a file",
  RecordInputs: "the hash is recorded",
  Finish: "the files are validated",
  Dies: "the run is killed, or uv or Blender fails",
  Edit: "an input changes",
};

export const step = (action, from, to) => {
  if (action === "UnlinkRecord" && to.recorded !== "none") return "the record is left in place";
  return steps[action] ?? action;
};
