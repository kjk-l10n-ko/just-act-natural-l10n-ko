// Replace Assembly-CSharp.dll ldstr operands by exact content: {english: korean} map -> patched dll.
// Optional --titles <map.json>: the panel header is built at run time from the panel code (UILobbyManager.DisplayPanel strips "Panel_"
// and sets titleText), so there is no literal to swap; a static KoPanelTitles.Map(string) is injected and called on the stripped code
// (unknown titles pass through unchanged). The panel codes themselves stay: animators and panel lookups use them.
// A key that matches no ldstr is an error (game update changed the string); every match is replaced (same literal = same display text).
using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

if (args.Length == 3 && args[0] == "--il")  // usage: dllpatch --il <in.dll> <Type::Method> : the method's instructions
{
    var res = new DefaultAssemblyResolver();
    res.AddSearchDirectory(Path.GetDirectoryName(Path.GetFullPath(args[1]))!);
    using var a3 = AssemblyDefinition.ReadAssembly(Path.GetFullPath(args[1]), new ReaderParameters { AssemblyResolver = res, InMemory = true });
    IEnumerable<TypeDefinition> Walk3(IEnumerable<TypeDefinition> ts) => ts.SelectMany(t => new[] { t }.Concat(Walk3(t.NestedTypes)));
    var want = args[2].Split("::");
    foreach (var t in Walk3(a3.MainModule.Types).Where(t => t.FullName.EndsWith(want[0])))
        foreach (var m in t.Methods.Where(m => m.Name == want[1] && m.HasBody))
        { Console.WriteLine($"== {t.FullName}::{m.Name}"); foreach (var i in m.Body.Instructions) Console.WriteLine(i); }
    return 0;
}
if (args.Length == 3 && args[0] == "--find")  // usage: dllpatch --find <in.dll> "a|b|c" : where each ldstr literal is used (method + the next two instructions)
{
    var wanted = args[2].Split('|').ToHashSet();
    var res = new DefaultAssemblyResolver();
    res.AddSearchDirectory(Path.GetDirectoryName(Path.GetFullPath(args[1]))!);
    using var a2 = AssemblyDefinition.ReadAssembly(Path.GetFullPath(args[1]), new ReaderParameters { AssemblyResolver = res, InMemory = true });
    IEnumerable<TypeDefinition> Walk(IEnumerable<TypeDefinition> ts) => ts.SelectMany(t => new[] { t }.Concat(Walk(t.NestedTypes)));
    int total = 0;
    foreach (var t in Walk(a2.MainModule.Types))
        foreach (var m in t.Methods.Where(m => m.HasBody))
        {
            var ins = m.Body.Instructions;
            for (int i = 0; i < ins.Count; i++)
                if (ins[i].OpCode.Code == Code.Ldstr && ++total > 0 && ins[i].Operand is string v && wanted.Any(w => v.Contains(w)))
                    Console.WriteLine($"{JsonSerializer.Serialize(v)}  in {t.FullName}::{m.Name}  next: " + string.Join(" ; ", ins.Skip(i + 1).Take(2).Select(x => x.ToString().Split(": ", 2).Last())));
        }
    Console.WriteLine($"scanned {total} ldstr");
    return 0;
}
if ((args.Length != 6 && args.Length != 8) || args[0] != "--dll" || args[2] != "--map" || args[4] != "--out" || (args.Length == 8 && args[6] != "--titles"))
{
    Console.Error.WriteLine("usage: dllpatch --dll <in.dll> --map <map.json> --out <out.dll> [--titles <titles.json>]");
    return 2;
}
var map = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(args[3]))!;
var dll = Path.GetFullPath(args[1]);
var resolver = new DefaultAssemblyResolver();
resolver.AddSearchDirectory(Path.GetDirectoryName(dll)!);
using var asm = AssemblyDefinition.ReadAssembly(dll, new ReaderParameters { AssemblyResolver = resolver, InMemory = true });

var hits = new Dictionary<string, int>();
IEnumerable<TypeDefinition> All(IEnumerable<TypeDefinition> ts) => ts.SelectMany(t => new[] { t }.Concat(All(t.NestedTypes)));
foreach (var type in All(asm.MainModule.Types))
    foreach (var method in type.Methods.Where(m => m.HasBody))
        foreach (var ins in method.Body.Instructions.Where(i => i.OpCode.Code == Code.Ldstr))
            if (ins.Operand is string s && map.TryGetValue(s, out var ko))
            {
                if (ko.Length == 0) throw new InvalidDataException($"empty replacement for {s}");
                ins.Operand = ko;
                hits[s] = hits.GetValueOrDefault(s) + 1;
            }
var missing = map.Keys.Except(hits.Keys).ToList();
if (missing.Count > 0) throw new InvalidDataException("not found in dll:\n  " + string.Join("\n  ", missing.Select(m => JsonSerializer.Serialize(m))));
if (args.Length == 8)
{
    var titles = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(args[7]))!;
    var disp = All(asm.MainModule.Types).Single(t => t.FullName.EndsWith("UILobbyManager")).Methods.Single(m => m.Name == "DisplayPanel");
    var ins = disp.Body.Instructions;
    var strRemove = ins.Single(i => i.OpCode.Code == Code.Callvirt && i.Operand is MethodReference r && r.Name == "Remove" && r.DeclaringType.FullName == "System.String");
    var strEq = ins.First(i => i.Operand is MethodReference r && r.Name == "op_Equality" && r.DeclaringType.FullName == "System.String").Operand;  // mscorlib reference taken from the game's own code
    var ts = asm.MainModule.TypeSystem;
    var type = new TypeDefinition("", "KoPanelTitles", TypeAttributes.Public | TypeAttributes.Abstract | TypeAttributes.Sealed | TypeAttributes.BeforeFieldInit, ts.Object);
    var map2 = new MethodDefinition("Map", MethodAttributes.Public | MethodAttributes.Static | MethodAttributes.HideBySig, ts.String);
    map2.Parameters.Add(new ParameterDefinition(ts.String));
    var il = map2.Body.GetILProcessor();
    foreach (var (en, ko) in titles)
    {
        if (ko.Length == 0) throw new InvalidDataException($"empty title for {en}");
        var next = il.Create(OpCodes.Nop);
        il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ldstr, en); il.Emit(OpCodes.Call, (MethodReference)strEq); il.Emit(OpCodes.Brfalse, next);
        il.Emit(OpCodes.Ldstr, ko); il.Emit(OpCodes.Ret); il.Append(next);
    }
    il.Emit(OpCodes.Ldarg_0); il.Emit(OpCodes.Ret);
    type.Methods.Add(map2);
    asm.MainModule.Types.Add(type);
    disp.Body.GetILProcessor().InsertAfter(strRemove, Instruction.Create(OpCodes.Call, map2));
    Console.WriteLine($"injected KoPanelTitles.Map ({titles.Count} titles) into DisplayPanel");
}
Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(args[5]))!);
asm.Write(args[5]);
Console.WriteLine($"patched {hits.Count} strings ({hits.Values.Sum()} ldstr) -> {args[5]}");
return 0;
