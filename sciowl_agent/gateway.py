import hashlib
import os
from . import swissprot
from pydantic import ValidationError
from .contracts import TOOLS, ExternalEvidence, external_evidence_schema
from .tooluniverse_backend import BackendError
from .science import Registry,load_atoms,inspect,analyze_msd
from .store import canonical
from .reliability import preflight, check_constraints


class Gateway:
    def __init__(self,store,registry=None,external=None):
        self.store=store
        self.registry=registry or Registry()
        from .tooluniverse_backend import ToolUniverseBackend
        self.external = external if external is not None else ToolUniverseBackend.from_environment()

        self.swissprot_db = os.environ.get("SCIOWL_SWISSPROT_DB")

    def lookup_schemas(self):
        schemas = dict(self.external.schemas) if self.external else {}
        if self.swissprot_db:
            schemas[swissprot.NAME] = swissprot.SCHEMA
        return schemas

    def selected_schemas(self, messages):
        from .discovery import selected_schemas
        external = self.lookup_schemas()
        schemas = selected_schemas(messages, external=external)
        if external:
            schemas.append(external_evidence_schema())
        return schemas

    def call(self,name,arguments,session_id="cli"):
        try:
            if self.swissprot_db and name == swissprot.NAME:
                return swissprot.lookup(self.store, self.swissprot_db, arguments)
            if self.external and name in self.external.schemas:
                return self.external.call(self.store, name, arguments)
            if name == "read_external_evidence" and (self.external or self.swissprot_db):
                from .tooluniverse_backend import evidence_page
                return evidence_page(self.store, **ExternalEvidence.model_validate(arguments).model_dump())
            if name not in TOOLS:
                raise ValueError("Tool not available")
            args=TOOLS[name][0].model_validate(arguments).model_dump()
            if name=="list_potentials":
                query=args["query"].casefold()
                matches=sorted(k for k,cfg in self.registry.entries.items()
                               if query in k.casefold() or query in str(cfg.get("backend", "")).casefold())
                page=matches[args["offset"]:args["offset"]+args["limit"]]
                summaries={}
                for key in page:
                    cfg=self.registry.entries[key]
                    summaries[key]={"backend":str(cfg.get("backend", ""))[:80],
                                    "domain":str(cfg.get("domain", ""))[:240],
                                    "demo_only":cfg.get("demo_only", True)}
                next_offset=args["offset"]+len(page)
                result={"potentials":summaries,"total":len(matches),
                        "next_offset":next_offset if next_offset<len(matches) else None,
                        "notice":"Compact catalog; check_potential validates exact compatibility. Compatibility is not accuracy validation."}
            elif name=="search_tools":
                from .discovery import search_tools
                external = self.lookup_schemas()
                descriptions = {k: v[1] for k, v in TOOLS.items()}
                descriptions.update({k: v["function"]["description"] for k, v in external.items()})
                result={"discovery":"tools", "tools":[
                    {"name":key,"description":descriptions[key][:240]}
                    for key in search_tools(args["query"], offset=args["offset"], external=external)],
                    "next_offset":args["offset"]+3 if len(search_tools(args["query"], limit=4, offset=args["offset"], external=external))>3 else None}
            elif name=="inspect_structure":
                result=inspect(load_atoms(self.store,args["structure_id"]))
            elif name=="check_potential":
                cfg=self.registry.checked(load_atoms(self.store,args["structure_id"]),args["potential_id"])
                result={"compatible":True,"demo_only":cfg.get("demo_only",True),"domain":cfg["domain"],
                        "warning":"Compatibility is not independent scientific validation"}
            elif name in ["get_job_status","get_result","cancel_job"]:
                j=self.store.cancel(args["job_id"]) if name=="cancel_job" else self.store.job(args["job_id"])
                result={"job_id":j["id"],"status":j["status"],"error":j["error"]}
                if name=="get_result":
                    if j["status"]!="completed":
                        result["ready"]=False
                        if j["status"] in ["failed","cancelled","interrupted"]:
                            failure={"job_id":j["id"],"status":j["status"],"error":j["error"],
                                     "input_structure_id":j["spec"]["arguments"].get("structure_id"),
                                     "input_structure_ids":j["spec"]["arguments"].get("structure_ids"),
                                     "notice":"No successful numerical result exists for this job"}
                            result["result_id"]=self.store.put_json(failure,"result")
                            result["result"]=failure
                    else:
                        result.update(ready=True,**j["result"])
                        result["result"]=self.store.get_json(j["result"]["result_id"],"result")
            elif name=="analyze_trajectory":
                data=analyze_msd(self.store,**args)
                aid=self.store.put_json(data,"analysis")
                result={"analysis_id":aid,**data}
            else:
                session = self.store.load_session(session_id) or {}
                check_constraints(session.get("constraints", {}), name, args)
                ids = args["structure_ids"] if name == "evaluate_structures" else [args["structure_id"]]
                for index, sid in enumerate(ids):
                    atoms = load_atoms(self.store, sid)
                    preflight(atoms, name, args)
                    checked = self.registry.checked(atoms, args["potential_id"], verify_assets=index == 0)
                    if index == 0:
                        cfg = checked
                spec={"operation":name,"arguments":args,"potential":cfg,"schema_version":1}
                key=hashlib.sha256((session_id+canonical(spec)).encode()).hexdigest()
                j=self.store.submit(spec,key)
                result={"job_id":j["id"],"status":j["status"],"idempotency_key":key}
            return {"ok":True,**result}
        except BackendError as exc:
            return {"ok":False,"error":{"code":"EXTERNAL_TOOL_ERROR","message":str(exc)}}
        except (ValueError,ValidationError,KeyError) as exc:
            return {"ok":False,"error":{"code":"INVALID_REQUEST","message":str(exc)[:2000]}}

