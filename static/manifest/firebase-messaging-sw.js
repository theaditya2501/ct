// 缓存的资源列表
const cacheName = 'my-site-cache';
const cacheAssets = [
  '/',
];

let errorUrls = {};
let lang = 'en';

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(cacheName)
      .then((cache) => {
        console.log('caches open');
        return cache.addAll(cacheAssets);
      })
      .then(() => {
        console.log('Assets cache');
      })
      .catch((error) => {
        console.log('cache error:', error);
      })
  );
});

self.addEventListener('fetch', (event) => {
	// console.log("-------------------->", event.request.url);
	// 检查是否是 JS 文件请求
	if (event.request.url.endsWith('.js')) {
		const url = new URL(event.request.url);  // 统一 URL 解析
	
		// 检查请求的 URL 是否是目标 URL
		if (errorUrls[url.href] && errorUrls[url.href] >= 1) {
			// const backupSuffix = `.t.js`;
			
			const backupSuffix = `?t=` + errorUrls[url.href];
			// 生成备用 URL
			const backupUrl = `${url.pathname}${backupSuffix}`;
	
			event.respondWith(
				fetch(backupUrl)
			);
		} 
	} 
});

self.addEventListener('activate', function (e) {
    console.log('SW Activate')
    e.waitUntil(
      caches.keys().then(function (keyList) {
        return Promise.all(keyList.map(function (key) {
          if (key !== cacheName) {
            console.log('SW Removing old cache', key)
            return caches.delete(key)
          }
        }))
      })
    )
    return self.clients.claim()
  })
  
  self.addEventListener('message', (event) => {
    if (event.data.action === 'errorUrls') {
      // const { key, value } = event.data;
		errorUrls = event.data.value
    }else if(event.data.action === 'lang'){
		lang = event.data.value
		// self.writeDataToIndexedDB('lang',lang)
	}
  });
  
  
  importScripts('/static/manifest/firebase-app-compat.js');
  importScripts('/static/manifest/firebase-messaging-compat.js');
  
const firebaseConfig = {
	  apiKey: "AIzaSyBjamY9L_xi_Nuxg25eScfz5XTZYm9ofic",
	  authDomain: "india-bc2a8.firebaseapp.com",
	  projectId: "india-bc2a8",
	  storageBucket: "india-bc2a8.firebasestorage.app",
	  messagingSenderId: "148580619619",
	  appId: "1:148580619619:web:a6a3d8d6d0daae247bef56"
	};
	
// 初始化 Firebase
// if (!firebase.getApps().length) {
//   firebase.initializeApp(firebaseConfig);
// } else {
// 	console.log("youle ++++++++++++++++");
//   // firebase.app(); // 如果 Firebase 已经初始化，直接使用现有实例
// }

firebase.initializeApp(firebaseConfig);


// 获取 Firebase Messaging 实例
const messaging = firebase.messaging();

// "{"msgType":1,"hiMsgContent":"印地语内容","msgTypeId":76,"enMsgContent":"Title Test","hiMsgTitle":"印地语标题","enMsgTitle":"Title Test"}"
// 监听后台消息
messaging.onBackgroundMessage(function(payload) {
  console.log('Received background message ', payload);
  let data = JSON.parse(payload.data.msgData) 
  const notificationTitle = lang == 'en' ? data.enMsgTitle : data.hiMsgTitle;
  
  // self.readDataFromIndexedDB('lang',(res)=>{
	  // console.log(res);
	  // lang = res.value;
	  const notificationOptions = {
	    body:  lang == 'en' ? data.enMsgContent : data.hiMsgContent,
	    icon: '/static/manifest/logo-192x192.png?1.0',
	  	data: data,
          image: data.enImg,   // 你的图片字段
	  };
	  
	  // 显示通知
	  self.registration.showNotification(notificationTitle, notificationOptions);
  // });

});

// 监听点击通知事件
self.addEventListener('notificationclick', function(event) {
  event.notification.close();  // 关闭通知
	// console.log('点击了通知 ', event);
  // 获取 data 字段
  const msgType = event.notification.data.msgType;
  const msgTypeId = event.notification.data.msgTypeId;
  const msgBody = event.notification.body;
  const msgUId = event.notification.data.msgUId;
  // 根据 route 信息打开对应页面
  event.waitUntil(
    // clients.openWindow(`${location.origin}${route}?id=${id}`)  // 打开页面并传递参数
	clients.openWindow(`${location.origin}?msgType=${msgType}&msgTypeId=${msgTypeId}&msgBody=${encodeURIComponent(msgBody || '')}&msgUId=${encodeURIComponent(msgUId || '')}`)  // 打开页面并传递参数
  );
});

// 在 Service Worker 中写入数据到 IndexedDB
function writeDataToIndexedDB(key,value) {
  const dbRequest = indexedDB.open('myDatabase', 2); // '1' 是数据库的版本号

  dbRequest.onupgradeneeded = function (event) {
    const db = event.target.result;
    // 创建一个对象存储区（如果不存在的话）
    if (!db.objectStoreNames.contains('myObjectStore')) {
      db.createObjectStore('myObjectStore',{ keyPath: 'key' });
    }
  };

  dbRequest.onsuccess = function (event) {
    const db = event.target.result;
    const transaction = db.transaction('myObjectStore', 'readwrite');
    const store = transaction.objectStore('myObjectStore');
    
    // 假设你要存储的数据为 { key: 'value' }
    // const data = { key: value };
	 const data = { key: key, value: value };
    store.put(data);  // 写入数据

    // 可选：监听事务的成功或失败
    transaction.oncomplete = function () {
      // console.log('Data successfully written to IndexedDB');
    };

    transaction.onerror = function () {
      // console.log('Error writing data to IndexedDB');
    };
  };

  dbRequest.onerror = function () {
    // console.log('Error opening IndexedDB');
  };
}


function readDataFromIndexedDB(key,callback) {
  const dbRequest = indexedDB.open('myDatabase', 2);

  dbRequest.onsuccess = function (event) {
    const db = event.target.result;
    const transaction = db.transaction('myObjectStore', 'readonly');
    const store = transaction.objectStore('myObjectStore');
    
    const request = store.get(key);  // 读取指定键的数据
    
    request.onsuccess = function () {
      const data = request.result;
      if (data) {
		  callback(data);
        // console.log('Data retrieved from IndexedDB:', data);
      } else {
        // console.log('No data found for the given key');
      }
    };

    request.onerror = function () {
      // console.log('Error retrieving data from IndexedDB');
    };
  };

  dbRequest.onerror = function () {
    // console.log('Error opening IndexedDB');
  };
}