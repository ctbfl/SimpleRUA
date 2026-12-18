// Some mount points reject directory fsync. Restrict the exception to the
// probed ancestors of this session and to the DSH attachment cache.
// Keep file fsync, integrity verification, and all other failures intact.
import { registerHooks } from 'node:module'

registerHooks({
  load(url, context, nextLoad) {
    const mod = nextLoad(url, context)
    if (!url.endsWith('/@deepseek-ai/dsh-attachment-local/lib/index.js')) return mod
    const before = String(mod.source)
    const dirSync = /(async function syncDirectory\(path\) \{[^}]*?)await handle\.sync\(\);/
    if (!dirSync.test(before)) throw Error('Unsupported DSH attachment plugin version')
    const source = before.replace(dirSync, `$1try {
        await handle.sync()
      } catch (e) {
        if (!JSON.parse(process.env.SIMPLE_RUA_UNSYNCABLE_DIRS).includes(path) || e.code !== 'EINVAL' || e.syscall !== 'fsync') throw e
        if (!syncDirectory.warned) console.error('DSH cache: directory fsync unsupported on a mount point. File sync retained.')
        syncDirectory.warned = true
      }`)
    return {...mod, source}
  }
})
